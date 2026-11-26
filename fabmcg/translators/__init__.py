import ast
from typing import Any, TextIO
from types import ModuleType
import os
import importlib.util
import collections
from collections.abc import Iterable, Callable, Mapping
import sys
from pathlib import Path
import enum

import numpy as np

from .. import ingredients


class Operator(enum.Enum):
    GET = enum.auto()
    ADD_SOURCE = enum.auto()
    ADD_BOTTOM_FLUX = enum.auto()
    ADD_SURFACE_FLUX = enum.auto()
    SET_DIAGNOSTIC = enum.auto()


ROUTINE2DOMAIN = {
    "process_bottom": ingredients.Domain.BOTTOM,
    "process_surface": ingredients.Domain.SURFACE,
}


class Expression:
    def __init__(self, value: str, tp: type):
        self.value = value
        self.type = tp

    def __str__(self) -> str:
        return self.value


class Function(Expression):
    def __init__(self, value: str, tp: Callable[..., type]):
        assert callable(tp), f"Expected a callable type for function {value}"
        self.value = value
        self.type = tp


class Block(collections.UserList["Block | Expression | str"]):
    """A nestable list of Fortran source lines.

    Each element of the list is either a plain ``str`` (a single Fortran
    statement) or a nested :class:`Block`.  Nesting increases the indentation
    level when the tree is serialised by :meth:`write`.

    Args:
        items: Initial contents of the block.
        separate: When ``True`` a blank line is emitted before and after the
            block, and between consecutive plain-string items inside it.
    """

    def __init__(self, items: Iterable = (), separate: bool = False):
        super().__init__(items)
        self.separate = separate

    def write(self, f: TextIO, depth: int = 0):
        """Write the block tree to *f* with two-space indentation per level.

        Args:
            f: A writable file-like object.
            depth: Current indentation depth (number of two-space levels to
                prepend).
        """
        if self.separate and self.data:
            f.write("\n")
        previous_at_top = False
        for item in self.data:
            if isinstance(item, Block):
                item.write(f, depth + 1)
                previous_at_top = False
            else:
                if previous_at_top and self.separate:
                    f.write("\n")
                f.write(f"{'  ' * depth}{item}\n")
                previous_at_top = True
        if self.separate and self.data:
            f.write("\n")


class FixedReturnType:
    def __init__(self, return_type: type):
        self.return_type = return_type

    def __call__(self, *args, **kwargs) -> type:
        return self.return_type


def get_type_from_args(*args: Expression) -> type:
    types = {arg.type for arg in args}
    if float in types:
        return float
    return args[0].type


def infer_type_from_annotation(node: ast.AST | None, default: type) -> type:
    if isinstance(node, ast.Name):
        return eval(node.id)
    return default


class Visitor(ast.NodeVisitor):
    """Base AST visitor that traverses a Python FABM model and collects type
    information, delegating the actual Fortran emission to abstract helper
    methods.

    Subclasses must implement the ``translate_*`` methods called from the
    visitor, which receive pre-processed arguments and return :class:`Block`
    instances or strings of Fortran code.

    Attributes:
        functions (set): Names of all callable identifiers that are allowed in
            expressions (pre-populated with ``min`` and ``max``).
        globals (OrderedDict): Module-level constant assignments mapped to
            ``(type, fortran_value)``.
        locals (OrderedDict): Local variable names encountered inside the
            current function body, mapped to their inferred Python types.
        module (ModuleType): The live Python module being translated (used for
            runtime introspection of class metadata such as state variables and
            parameters).
        cls (type[ingredients.Model] or None): The :class:`ingredients.Model`
            subclass currently being visited, or ``None`` when outside a class
            definition.
        args (OrderedDict): Argument names of the current function, mapped to
            their types.
        return_name (str or None): Name used for the Fortran function result
            variable.
        return_type (type or None): Inferred return type of the current
            function.
        self_name (str or None): The name of the first parameter of a class
            method (usually ``'self'``).
        readable (dict): Attribute names readable inside the current class
            (state variables, dependencies, and parameters).
        read (OrderedDict): Subset of *readable* that have actually been
            accessed in the current method body; used to emit ``GET`` macro
            calls.
    """

    UNARYOPS: Mapping[type[ast.unaryop], str]
    BINOPS: Mapping[type[ast.operator], str]
    CMPOPS: Mapping[type[ast.cmpop], str]
    NUMPY_UFUNCS: Mapping[np.ufunc, str]

    def __init__(self, module: ModuleType):
        self.module = module
        self.globals = dict[str, type]()
        self.locals = dict[str, type]()
        self.args = dict[str, type]()
        self.scope = collections.ChainMap(self.locals, self.args, self.globals)

        self.functions = dict[str, Callable[..., type]](
            min=get_type_from_args, max=get_type_from_args
        )

        # context when inside a class or function
        self.cls: type[ingredients.Model] | None = None
        self.return_name: str | None = None
        self.return_type: type | None = None
        self.self_name: str | None = None
        self.readable: dict[
            str,
            ingredients.BaseStateVariable
            | ingredients.BaseDependency
            | ingredients.Parameter,
        ] = {}
        self.read: dict[
            ingredients.BaseStateVariable | ingredients.BaseDependency,
            bool,
        ] = {}

    def visit_Module(self, node: ast.Module) -> Block:
        """Visit the top-level module node.

        Collects module-level constant assignments and function names, then
        dispatches to :meth:`translate_module` with the translated classes and
        functions.
        """
        self.globals.clear()

        # global scalars
        globals = dict[str, Expression]()
        for child in node.body:
            if isinstance(child, ast.Assign):
                assert len(child.targets) == 1 and isinstance(
                    child.targets[0], ast.Name
                )
                translated_value = self.visit(child.value)
                assert isinstance(translated_value, Expression)
                globals[child.targets[0].id] = translated_value
                self.globals[child.targets[0].id] = translated_value.type

        # global functions
        functions: list[Block] = []
        for child in node.body:
            if isinstance(child, ast.FunctionDef):
                translated_function = self.visit(child)
                functions.append(translated_function)
                self.functions[child.name] = FixedReturnType(
                    translated_function.return_type
                )

        classes: list[tuple[Block, Block]] = []
        for n in node.body:
            if isinstance(n, ast.ClassDef):
                classes.append(self.visit(n))
        return self.translate_module(self.module.__name__, classes, functions, globals)

    def visit_ClassDef(self, node: ast.ClassDef) -> tuple[Block, Block]:
        """Visit a class definition that must subclass :class:`ingredients.Model`.

        Populates *readable* with the class's state variables, dependencies,
        and parameters, visits all method definitions, and delegates to
        :meth:`translate_class`.  Cleans up class-level state on exit.
        """
        assert self.cls is None, "nested classes not supported"
        cls: type = getattr(self.module, node.name)
        assert issubclass(cls, ingredients.Model)
        self.cls = cls
        self.readable.update(self.cls.state_variables)
        self.readable.update(self.cls.dependencies)
        self.readable.update(self.cls.parameters)

        funcs = {}
        for n in node.body:
            if isinstance(n, ast.FunctionDef):
                funcs[n.name] = self.visit(n)

        res = self.translate_class(node.name, self.cls, funcs)

        self.cls = None
        self.readable.clear()

        return res

    def visit_FunctionDef(self, node: ast.FunctionDef) -> Block:
        """Visit a function or class-method definition.

        For class methods the method body is translated via
        :meth:`translate_method`; for module-level functions via
        :meth:`translate_function`.  In both cases argument and local-variable
        type information is reset before and after the visit.
        """
        self.locals.clear()
        if self.cls:
            # class method
            self.self_name = node.args.args[0].arg
            self.read.clear()
        else:
            # regular [unbound] function
            for a in node.args.args:
                self.args[a.arg] = infer_type_from_annotation(a.annotation, float)
            self.return_name = node.name

        body_block = Block()
        for n in node.body:
            body_block.extend(self.visit(n))

        if self.cls:
            # class method
            domain = ROUTINE2DOMAIN.get(node.name, ingredients.Domain.INTERIOR)
            translation = self.translate_method(
                node.name, domain, body_block, self.cls, self.read, self.locals
            )
        else:
            # regular [unbound] function
            return_type = infer_type_from_annotation(node.returns, float)
            translation = self.translate_function(
                node.name, body_block, self.args, return_type, self.locals
            )
            translation.return_type = return_type
            self.args.clear()
            self.return_name = None
        return translation

    def visit_If(self, node: ast.If) -> Block:
        """Translate a Python ``if``/``else`` statement to Fortran ``if/then/end if``."""
        block = Block([f"if ({self.visit(node.test)}) then"])
        for n in node.body:
            block.append(self.visit(n))
        if node.orelse:
            block.append("else")
            for n in node.orelse:
                block.append(self.visit(n))
        block.append("end if")
        return block

    def visit_Return(self, node: ast.Return) -> Block:
        """Translate a ``return`` statement to a Fortran result assignment plus ``return``."""
        assert self.return_name
        assert node.value is not None
        return Block([f"{self.return_name} = {self.visit(node.value)}", "return"])

    def visit_Assign(self, node: ast.Assign) -> Block:
        """Translate an assignment statement.

        Handles two cases:

        * Assignment to a plain name — treated as a local variable; the name
          and its inferred type are recorded in *locals*.
        * Assignment to a ``self.<attr>`` attribute — the attribute must be a
          diagnostic variable.
        """
        assert len(node.targets) == 1, "assign to multipe targets not supported"
        target = node.targets[0]
        if isinstance(target, ast.Name):
            # assign to local name
            translated_value = self.visit(node.value)
            self.locals[target.id] = translated_value.type
            return Block([f"{target.id} = {translated_value}"])
        else:
            assert isinstance(target, ast.Attribute)
            # assign to attribute - typically a diagnostic variable
            assert self.cls
            self.ensure_self(target.value)
            diag = self.cls.diagnostic_variables.get(target.attr)
            assert (
                diag
            ), f"Cannot assign to {target.attr} because it is not a diagnostic variable"
            return self.translate_variable_assignment(
                diag, self.visit(node.value), Operator.SET_DIAGNOSTIC
            )

    def visit_AnnAssign(self, node: ast.AnnAssign) -> Block | None:
        """Translate an annotated assignment to a local variable declaration plus assignment."""
        assert isinstance(node.target, ast.Name)
        self.locals[node.target.id] = infer_type_from_annotation(node.annotation, float)
        if node.value is not None:
            translated_value = self.visit(node.value)
            return Block([f"{node.target.id} = {translated_value}"])

    def visit_AugAssign(self, node: ast.AugAssign) -> Block:
        """Translate an augmented assignment (``+=`` / ``-=``) on a state variable flux.

        Only ``self.<statevar>.source``, ``.bottom_flux``, and
        ``.surface_flux`` are supported.  Delegates to
        :meth:`translate_variable_assignment`.
        """
        assert self.cls
        assert isinstance(node.target, ast.Attribute)
        op = {
            "source": Operator.ADD_SOURCE,
            "bottom_flux": Operator.ADD_BOTTOM_FLUX,
            "surface_flux": Operator.ADD_SURFACE_FLUX,
        }[node.target.attr]
        owner = node.target.value
        assert isinstance(owner, ast.Attribute)
        statevar = self.cls.state_variables[owner.attr]
        assert (
            isinstance(statevar, ingredients.InteriorStateVariable)
            or op == Operator.ADD_SOURCE
        )
        assert statevar is not None
        self.ensure_self(owner.value)
        assert isinstance(node.op, (ast.Add, ast.Sub))
        value = self.visit(node.value)
        if isinstance(node.op, ast.Sub):
            assert isinstance(value, Expression)
            value = self.make_expression(f"(-{value})", value.type)
        return self.translate_variable_assignment(statevar, value, op)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Expression:
        """Translate a unary operation to a parenthesised Fortran expression."""
        operand = self.visit(node.operand)
        assert isinstance(operand, Expression)
        op = self.UNARYOPS[type(node.op)]
        return self.make_expression(f"({op}{operand})", operand.type)

    def visit_BinOp(self, node: ast.BinOp) -> Expression:
        """Translate a binary operation to a parenthesised Fortran expression."""
        left = self.visit(node.left)
        right = self.visit(node.right)
        assert isinstance(left, Expression) and isinstance(right, Expression)
        op = self.BINOPS[type(node.op)]
        tp = left.type if left.type == right.type and node.op != ast.Div else float
        return self.make_expression(f"({left} {op} {right})", tp)

    def visit_Compare(self, node: ast.Compare) -> Expression:
        """Translate a comparison expression to a Fortran relational expression."""
        assert len(node.ops) == 1 and len(node.comparators) == 1
        left = self.visit(node.left)
        right = self.visit(node.comparators[0])
        op = self.CMPOPS[type(node.ops[0])]
        return self.make_expression(f"({left} {op} {right})", bool)

    def visit_Attribute(self, node: ast.Attribute) -> Expression | None:
        """Translate attribute access.

        * When the attribute is being *called* (flagged by ``node.called``)
          the owning object must be a module and the attribute a NumPy ufunc;
          the corresponding Fortran intrinsic name is returned.
        * Otherwise the attribute is expected to be a readable member of the
          current class (state variable, dependency, or parameter).  Non-
          parameter members are recorded in *read* so that emitter can insert
          the appropriate ``GET`` macro call.
        """
        if isinstance(node.ctx, ast.Load):
            # Attribute is being read from, not assigned to or deleted.
            if getattr(node, "called", False):
                assert isinstance(node.value, ast.Name)
                m = getattr(self.module, node.value.id)
                f = getattr(m, node.attr)
                return Function(self.NUMPY_UFUNCS[f], lambda *args: float)
            else:
                self.ensure_self(node.value)
                obj = self.readable.get(node.attr)
                assert obj, f"Do not know how to load {node.attr} (line {node.lineno})"
                if isinstance(obj, ingredients.Parameter):
                    return self.make_expression(f"self%{node.attr}", obj.type)
                else:
                    self.read[obj] = True
                    return self.make_expression(
                        self.translate_variable_read(obj), float
                    )

    def visit_Name(self, node: ast.Name) -> Expression | Function:
        """Return the identifier string, validating that called names are known functions."""
        if node.id in self.scope:
            return self.make_expression(node.id, self.scope[node.id])
        else:
            return Function(node.id, self.functions[node.id])

    def visit_Constant(self, node: ast.Constant) -> Expression:
        """Translate a literal constant via :meth:`translate_constant`."""
        return self.translate_constant(node.value)

    def visit_Call(self, node: ast.Call) -> Expression:
        """Translate a function or method call to a Fortran call expression."""
        assert not node.keywords, "keyword arguments are not supported"
        node.func.called = True
        fn = self.visit(node.func)
        assert isinstance(fn, Function)
        args = [self.visit(n) for n in node.args]
        return self.make_expression(f"{fn}({', '.join(map(str,args))})", fn.type(*args))

    def ensure_self(self, node: ast.AST):
        """Assert that *node* is a Name node referencing the method's self parameter."""
        assert isinstance(node, ast.Name) and node.id == self.self_name

    def translate_module(
        self,
        name: str,
        classes: Iterable[tuple[Block, Block]],
        functions: Iterable[Block],
        globals: Mapping[str, Expression],
    ) -> Block:
        raise NotImplementedError

    def translate_class(
        self, name: str, cls: type[ingredients.Model], funcs: Mapping[str, Block]
    ) -> tuple[Block, Block]:
        raise NotImplementedError

    def translate_function(
        self,
        name: str,
        body_block: Block,
        args: Mapping[str, type],
        return_type: type,
        locals: Mapping[str, type],
    ) -> Block:
        raise NotImplementedError

    def translate_method(
        self,
        name: str,
        domain: ingredients.Domain,
        body_block: Block,
        cls: type[ingredients.Model],
        inputs: Iterable[ingredients.BaseStateVariable | ingredients.BaseDependency],
        locals: Mapping[str, type],
    ) -> Block:
        raise NotImplementedError

    def translate_constant(self, value: Any) -> Expression:
        raise NotImplementedError

    def translate_variable_read(
        self, var: ingredients.BaseStateVariable | ingredients.BaseDependency
    ) -> str:
        return var.name

    def translate_variable_assignment(
        self,
        var: ingredients.BaseStateVariable | ingredients.BaseDiagnosticVariable,
        value,
        op: Operator,
    ):
        raise NotImplementedError

    def make_expression(self, value: Any, tp: type) -> Expression:
        return Expression(value, tp)

    @classmethod
    def translate(
        cls, fn: os.PathLike, outpath: os.PathLike | None = None, **kwargs
    ) -> Block:
        """Translate a Python FABM model file.

        The function imports the specified file as a Python module (so that
        class/attribute metadata defined at runtime is available), then parses
        the same file as an Abstract Syntax Tree (AST).

        Args:
            fn: Path to the input Python source file.
            outpath: Path for the output Fortran file. When ``None`` the Fortran
                source is written to *stdout*.
        """
        # Load the module
        path = Path(fn)
        spec = importlib.util.spec_from_file_location(path.stem, path)
        assert spec is not None
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)

        # Get abstract syntax tree
        with open(path) as f:
            tree = ast.parse(f.read(), type_comments=True)

        # Translate each AST node
        vis = cls(module, **kwargs)
        translation = vis.visit(tree)

        # Write final translation to file or stdout
        out = sys.stdout if outpath is None else open(outpath, "w")
        translation.write(out)
        if out is not sys.stdout:
            out.close()

        return translation
