"""Translate a Python-based FABM model description into a Fortran/FABM module.

The translator loads a Python source file that defines one or more
:class:`ingredients.Model` subclasses and optional helper functions, parses it
into an abstract syntax tree (AST), and emits an equivalent Fortran 90 source
file that is compatible with the Framework for Aquatic Biogeochemical Models
(FABM).

Example:
    From the command line::

        python -m fabmcg.translators.fabm ergom.py ergom.F90

    Programmatically::

        from fabmcg.translators.fabm import Translator
        Translator.translate("ergom.py", "ergom.F90")

Key components:
    * :class:`Translator` — concrete subclass of :class:`Visitor` that emits
      FABM-specific Fortran constructs (``type_base_model`` extensions, loop
      macros, registration calls, …).
"""

import ast
from collections.abc import Iterable, Mapping
import argparse
import enum

import numpy as np

from .. import ingredients
from . import Visitor, Block, Expression, Any, Operator

# Mapping from Python built-in types to their Fortran equivalents.
FORTRAN_TYPES = {float: "real(rk)", int: "integer", bool: "logical"}

DOMAIN2MACROS = {
    ingredients.Domain.INTERIOR: {
        Operator.GET: "_GET_",
        Operator.SET_DIAGNOSTIC: "_SET_DIAGNOSTIC_",
        Operator.ADD_SOURCE: "_ADD_SOURCE_",
        Operator.ADD_BOTTOM_FLUX: "_ADD_BOTTOM_FLUX_",
        Operator.ADD_SURFACE_FLUX: "_ADD_SURFACE_FLUX_",
    },
    ingredients.Domain.BOTTOM: {
        Operator.GET: "_GET_BOTTOM_",
        Operator.ADD_SOURCE: "_ADD_BOTTOM_SOURCE_",
    },
    ingredients.Domain.SURFACE: {
        Operator.GET: "_GET_SURFACE_",
        Operator.ADD_SOURCE: "_ADD_SURFACE_SOURCE_",
    },
}

METHODMAP = {
    "process_interior": "do",
    "process_bottom": "do_bottom",
    "process_surface": "do_surface",
}


class Dialect(enum.Enum):
    CPU = enum.auto()
    GPU_OPENMP = enum.auto()


class Translator(Visitor):
    """Concrete translator that emits FABM-compatible Fortran source.

    Inherits all AST visiting logic from :class:`Visitor` and provides the
    ``translate_*`` implementations that produce actual Fortran text.

    The generated Fortran follows the FABM conventions:
    * The module includes `fabm_driver.h` and adds ``use fabm_types``
    * Model classes are added as derived types that extend ``type_base_model``
    * Class methods become subroutines that use the
      ``_LOOP_BEGIN_`` / ``_LOOP_END_`` (and bottom/surface variants) macros.
    * State-variable flux increments use the ``_ADD_SOURCE_``-family macros.
    * Diagnostic assignments use the ``_SET_DIAGNOSTIC_``-family macros.
    * Scalar helper functions are emitted as elemental functions.
    """

    # Mapping from Python AST binary-operator nodes to Fortran operators.
    BINOPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "**"}

    # Mapping from Python AST unary-operator nodes to Fortran operators.
    UNARYOPS = {ast.UAdd: "+", ast.USub: "-"}

    # Mapping from Python AST comparison-operator nodes to Fortran operators.
    CMPOPS = {
        ast.Eq: "==",
        ast.NotEq: "/=",
        ast.Gt: ">",
        ast.GtE: ">=",
        ast.Lt: "<",
        ast.LtE: "<=",
    }

    # Mapping from NumPy ufunc objects to the equivalent Fortran intrinsic names.
    NUMPY_UFUNCS = {
        np.exp: "exp",
        np.tanh: "tanh",
        np.log10: "log10",
        np.log: "log",
        np.sqrt: "sqrt",
    }

    def __init__(self, module, dialect: Dialect = Dialect.CPU):
        super().__init__(module)
        self.dialect = dialect

    def translate_module(
        self,
        name: str,
        classes: Iterable[tuple[Block, Block]],
        functions: Iterable[Block],
        globals: Mapping[str, Expression],
    ) -> Block:
        """Emit the top-level Fortran ``module`` block.

        Args:
            name: Module name (derived from the source file stem).
            classes: Iterable of ``(declaration_block, body_block)`` pairs
                produced by :meth:`translate_class`.
            functions: Iterable of function body :class:`Block` produced by
                :meth:`translate_function`.
            globals: Module-level constants mapping name to :class:`Expression`.
        """
        declarations = Block(
            ["use fabm_types", "implicit none", "private"], separate=True
        )
        for varname, expr in globals.items():
            declarations.append(
                f"{FORTRAN_TYPES[expr.type]}, parameter :: {varname} = {expr}"
            )
        contains = Block(separate=True)
        for class_declarations, class_body in classes:
            declarations.extend(class_declarations)
            contains.extend(class_body)
        for function_body in functions:
            contains.extend(function_body)
        module_block = Block(
            [
                '#include "fabm_driver.h"',
                f"module {name}",
                declarations,
                "contains",
                contains,
                "end module",
            ],
            separate=True,
        )
        module_block.name = name
        module_block.model_types = [d.name for d, _ in classes]
        return module_block

    def translate_class(
        self, name: str, cls: type[ingredients.Model], funcs: Mapping[str, Block]
    ) -> tuple[Block, Block]:
        """Emit the Fortran derived-type declaration and its procedure bodies.

        Generates:
        * A ``type, extends(type_base_model)`` declaration with ``id_*``
          fields for each state variable, diagnostic, and dependency, and
          plain scalar fields for each parameter.
        * A ``subroutine initialize`` that calls the FABM ``register_*`` and
          ``get_parameter`` routines.
        * All translated method subroutines.

        Returns:
            tuple: ``(declaration_block, body_block)`` to be inserted into the
                module.
        """
        funcs = dict(funcs)
        if self.dialect == Dialect.GPU_OPENMP:
            funcs.update(
                transfer_to_device=Block(
                    [
                        "subroutine transfer_to_device(self)",
                        Block(
                            [
                                f"class (type_{name}), intent(in) :: self",
                                "!$omp target update to(self)",
                            ]
                        ),
                        "end subroutine transfer_to_device",
                    ]
                ),
                finalize=Block(
                    [
                        "subroutine finalize(self)",
                        Block(
                            [
                                f"class (type_{name}), intent(inout) :: self",
                                "!$omp target exit data map(delete: self)",
                                "call self%type_base_model%finalize()",
                            ]
                        ),
                        "end subroutine finalize",
                    ]
                ),
            )

        type_contains = Block(["procedure :: initialize"])
        type_contains.extend(
            f"procedure :: {METHODMAP.get(fname, fname)}" for fname in funcs
        )

        func_block = Block()
        for fnbody in funcs.values():
            func_block.extend(fnbody)

        # Translate to Fortran/FABM
        # Note that calls to registration routines (register_state_variable,
        # register_diagnostic_variable, register_dependency) do not need to include
        # the domain, as they are implemented as generic procedures in FABM.
        initialize_body = Block(
            [
                f"class(type_{name}), intent(inout), target :: self",
                "integer, intent(in) :: configunit",
            ]
        )
        type_members: dict[str, str] = {}

        def add_member(ftype, name):
            key = name.lower()
            if key in type_members:
                raise ValueError(f"Duplicate type member: {name}")
            type_members[key] = f"{ftype} :: {name}"

        INFIXES = {
            ingredients.Domain.INTERIOR: "",
            ingredients.Domain.BOTTOM: "_bottom",
            ingredients.Domain.SURFACE: "_surface",
        }
        for vname, var in cls.state_variables.items():
            type_name = f"type{INFIXES[var.domain]}_state_variable_id"
            add_member(f"type({type_name})", f"id_{vname}")
            initialize_body.append(
                f"call self%register_state_variable("
                f"self%id_{vname}, '{vname}', '{var.units}', '{var.long_name}'"
                ")"
            )
        for vname, var in cls.diagnostic_variables.items():
            type_name = f"type{INFIXES[var.domain]}_diagnostic_variable_id"
            add_member(f"type({type_name})", f"id_{vname}")
            initialize_body.append(
                f"call self%register_diagnostic_variable("
                f"self%id_{vname}, '{vname}', '{var.units}', '{var.long_name}'"
                ")"
            )
        for vname, var in cls.dependencies.items():
            type_name = f"type{INFIXES[var.domain]}_dependency_id"
            add_member(f"type({type_name})", f"id_{vname}")
            if isinstance(var, ingredients.StandardDependency):
                strargs = f"standard_variables%{var.long_name}"
            else:
                strargs = f"'{vname}', '{var.units}', '{var.long_name}'"
            initialize_body.append(
                f"call self%register_dependency(self%id_{vname}, {strargs})"
            )
        for vname, var in cls.parameters.items():
            add_member(FORTRAN_TYPES[var.type], vname)
            default = self.translate_constant(var.default)
            initialize_body.append(
                f"call self%get_parameter("
                f"self%{vname}, '{vname}', '{var.units}', '{var.long_name}'"
                f", default={default}"
                ")"
            )
        if self.dialect == Dialect.GPU_OPENMP:
            initialize_body.append("!$omp target enter data map(to: self)")
            
        declaration = Block(
            [
                f"type, extends(type_base_model), public :: type_{name}",
                Block(t for t in type_members.values()),
                "contains",
                type_contains,
                "end type",
            ]
        )
        procedures = Block(
            [
                "subroutine initialize(self, configunit)",
                initialize_body,
                "end subroutine initialize",
            ]
            + func_block
        )
        declaration.name = name
        return declaration, procedures

    def translate_function(
        self,
        name: str,
        body_block: Block,
        args: Mapping[str, type],
        return_type: type,
        locals: Mapping[str, type],
    ) -> Block:
        """Emit a Fortran ``elemental function`` for a module-level Python function.

        All arguments are declared ``intent(in)``.
        """
        arg_block = Block()
        for argname, argtype in args.items():
            arg_block.append(f"{FORTRAN_TYPES[argtype]}, intent(in) :: {argname}")
        arg_block.extend(f"{FORTRAN_TYPES[t]} :: {n}" for n, t in locals.items())
        strreturn_type = FORTRAN_TYPES[return_type]
        strargs = ", ".join(args)
        if self.dialect == Dialect.GPU_OPENMP:
            arg_block.insert(0, "!$omp declare target")  # device_type(nohost)
        return Block(
            [
                f"elemental {strreturn_type} function {name}({strargs})",
                arg_block,
                body_block,
                f"end function {name}",
            ]
        )

    def translate_method(
        self,
        name: str,
        domain: ingredients.Domain,
        body_block: Block,
        cls: type[ingredients.Model],
        inputs: Iterable[ingredients.BaseStateVariable | ingredients.BaseDependency],
        locals: Mapping[str, type],
    ) -> Block:
        """Emit a FABM ``subroutine`` for a class method.

        Selects the correct FABM loop-macro variant (interior, bottom, or
        surface) based on the method name, emits ``GET`` macros for every
        readable variable that was actually accessed in the method body, and
        wraps the translated body in the appropriate ``_LOOP_BEGIN_`` /
        ``_LOOP_END_`` pair.

        Args:
            name: Python method name (e.g. ``process_interior``, ``process_bottom``, ``process_surface``).
            body_block: Pre-translated :class:`Block` of Fortran statements
                for the body.
            cls: The owning :class:`ingredients.Model` subclass.
            inputs: Ordered collection of :class:`ingredients.Base` objects
                that were read inside the method. For each of these the value will be retrieved
                by emitting an appropriate ``GET`` macro call.
            locals: Local variable names and types declared inside the method.
        """
        fname = METHODMAP.get(name, name)
        args, loop = {
            ingredients.Domain.INTERIOR: ("_ARGUMENTS_DO_", "_LOOP_"),
            ingredients.Domain.BOTTOM: ("_ARGUMENTS_DO_BOTTOM_", "_BOTTOM_LOOP_"),
            ingredients.Domain.SURFACE: ("_ARGUMENTS_DO_SURFACE_", "_SURFACE_LOOP_"),
        }[domain]
        decl_block = Block()
        decl_block.append(f"class (type_{cls.__name__}), intent(in) :: self")
        decl_block.append(f"_DECLARE{args}")
        decl_block.extend(f"real(rk) :: {v.name}" for v in inputs)
        decl_block.extend(f"{FORTRAN_TYPES[t]} :: {n}" for n, t in locals.items())
        localnames = {"l__", "m__"}
        localnames.update(locals)
        localnames.update(v.name for v in inputs)
        get_block = Block()
        for v in inputs:
            macro = DOMAIN2MACROS[v.domain][Operator.GET]
            get_block.append(f"{macro}(self%id_{v.name}, {v.name})")
        exe_block = Block(
            [
                f"{loop}BEGIN_",
                get_block,
                body_block,
                f"{loop}END_",
            ]
        )
        if self.dialect == Dialect.GPU_OPENMP:
            # NB on NVIDIA GPUs, an OpenMP team will execute on a single Streaming Multiprocessor (SM)
            # which has multiple CUDA cores. Thus, full use of the GPU requires multiple teams (teams distribute)
            # as well as parallelism within each team ("parallel do")
            exe_block.insert(
                0,
                f"!$omp target teams distribute parallel do simd private({','.join(localnames)}) map(alloc: self, cache) defaultmap(none)",  # NB map(alloc ...) because nvfortran 26.1 does not support "present"
            )
            # f"!$omp target teams loop private({','.join(localnames)}) map(alloc: self, cache) defaultmap(none)",   # leave teams/threads to host, but really inefficient...
        return Block(
            [
                f"subroutine {fname}(self, {args})",
                decl_block,
                exe_block,
                f"end subroutine {fname}",
            ]
        )

    def translate_constant(self, value) -> Expression:
        """Convert a Python literal value to its Fortran source representation.

        * ``float`` values are suffixed with ``_rk``.
        * ``bool`` values become ``.true.`` / ``.false.``.
        * All other values are rendered with ``repr()``.
        """
        if isinstance(value, float):
            return Expression(f"{value}_rk", float)
        elif isinstance(value, bool):
            return Expression(".true." if value else ".false.", bool)
        else:
            return Expression(repr(value), type(value))

    def translate_assignment(
        self,
        var: ingredients.BaseStateVariable | ingredients.BaseDiagnosticVariable,
        value,
        op: Operator,
    ) -> Block:
        """Return the Fortran ``ADD_SOURCE``-family macro call for *var*.

        Args:
            var: The state variable whose source is being modified.
            value: The Fortran expression string to add.
            type: One of ``'source'``, ``'bottom_flux'``, or
                ``'surface_flux'``; selects the appropriate FABM macro.
        """
        macro = DOMAIN2MACROS[var.domain][op]
        return Block([f"{macro}(self%id_{var.name}, {value})"])

    def make_expression(self, value: Any, tp: type) -> Expression:
        assert tp in FORTRAN_TYPES, f"Unsupported type {tp}"
        return super().make_expression(value, tp)


def generate_institute_files(institute_name: str, block: Block):
    cases = "\n".join(
        [
            f"         case ('{name}'); allocate(type_{name}::model)"
            for name in getattr(block, "model_types", [])
        ]
    )
    with open(f"{institute_name}_model_library.F90", "w") as f:
        f.write(f"""
module {institute_name}_model_library

   use fabm_types, only: type_base_model_factory, type_base_model

   implicit none

   private

   type, extends(type_base_model_factory) :: type_factory
   contains
      procedure :: create
   end type

   type (type_factory), save, target, public :: {institute_name}_model_factory

contains

   subroutine create(self, name, model)

      use {block.name}
      ! Add new {institute_name} models here

      class (type_factory), intent(in) :: self
      character(*),         intent(in) :: name
      class (type_base_model), pointer :: model

      select case (name)
{cases}
         ! Add new {institute_name} models here
      end select

   end subroutine

end module
""")
    with open("CMakeLists.txt", "w") as f:
        f.write(f"""
add_library(fabm_models_{institute_name} OBJECT
            {institute_name}_model_library.F90
            {block.file}
           )

target_link_libraries(fabm_models_{institute_name} PRIVATE fabm_base)
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", help="Python file to convert to FABM/Fortran")
    parser.add_argument(
        "out",
        help="Fortran file to write to (default to stdout)",
        nargs="?",
        default=None,
    )
    parser.add_argument(
        "--institute",
        help="Create institute files (library, CMakeLists.txt)",
        default=None,
    )
    parser.add_argument(
        "--dialect",
        help="Select the Fortran dialect (default: CPU)",
        choices=[d.name for d in Dialect],
        default=Dialect.CPU.name,
    )
    args = parser.parse_args()
    block = Translator.translate(args.file, args.out, dialect=Dialect[args.dialect])

    if args.institute:
        block.file = args.out
        generate_institute_files(args.institute, block)
