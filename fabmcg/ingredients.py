import enum
from abc import ABC, abstractmethod
from typing import TypeVar, overload, Optional, NoReturn, Generic, Any, NamedTuple
from collections.abc import Iterable, Mapping, Callable

import numpy as np

T = TypeVar("T")
VT = TypeVar("VT")


class Domain(enum.Enum):
    INTERIOR = enum.auto()
    BOTTOM = enum.auto()
    SURFACE = enum.auto()
    GLOBAL = enum.auto()


class StandardVariable(NamedTuple):
    long_name: str
    units: str
    domain: Domain = Domain.INTERIOR


class StandardVariablesTuple:
    surface_downwelling_photosynthetic_radiative_flux = StandardVariable(
        "surface_downwelling_photosynthetic_radiative_flux",
        "W m-2",
        domain=Domain.SURFACE,
    )
    downwelling_photosynthetic_radiative_flux = StandardVariable(
        "downwelling_photosynthetic_radiative_flux", "W m-2"
    )
    temperature = StandardVariable("temperature", "degrees_C")
    practical_salinity = StandardVariable("practical_salinity", "PSU")
    wind_speed = StandardVariable("wind_speed", "m s-1", domain=Domain.SURFACE)
    bottom_stress = StandardVariable("bottom_stress", "Pa", domain=Domain.BOTTOM)


STANDARD_VARIABLES = StandardVariablesTuple()


class Base(Generic[T, VT], ABC):
    domain: Domain

    @abstractmethod
    def __init__(
        self,
        long_name: str,
        units: str,
        cast: Callable[[VT], T],
        default: Optional[VT] = None,
    ) -> None:
        self.__doc__ = f"{long_name} ({units}) [{self.__class__.__name__}]"
        self.long_name = long_name
        self.units = units
        self.cast = cast
        self.default = default

    def __set_name__(self, owner: type["Model"], name: str) -> None:
        self.name = name
        self._name = "_" + name
        # Ensure the subclass has its own private list of variables
        if "_vars" not in owner.__dict__:
            owner._vars = list(owner._vars)
        owner._vars.append(self)

    @overload
    def __get__(self, instance: None, owner: type["Model"]) -> "Base[T, VT]": ...
    @overload
    def __get__(self, instance: "Model", owner: type["Model"]) -> T: ...
    def __get__(
        self, instance: "Model | None", owner: type["Model"]
    ) -> "T | Base[T, VT]":
        if instance is None:
            return self
        return getattr(instance, self._name)

    def __set__(self, instance: "Model", value: Any) -> None:
        setattr(instance, self._name, self.transform(value))

    def transform(self, value: VT) -> T:
        return self.cast(value)


class Parameter(Base[T, T], ABC):
    domain = Domain.GLOBAL

    @abstractmethod
    def __init__(
        self, long_name: str, units: str, type: type[T], default: Optional[T] = None
    ):
        self.type = type
        super().__init__(long_name, units, default=default, cast=type)


class BoolParameter(Parameter[bool]):
    def __init__(self, long_name: str, default: Optional[bool] = None):
        super().__init__(long_name, "", default=default, type=bool)


class StringParameter(Parameter[str]):
    def __init__(self, long_name: str, default: Optional[str] = None):
        super().__init__(long_name, "", default=default, type=str)


class BoundedParameter(Parameter[T], ABC):
    @abstractmethod
    def __init__(
        self,
        long_name: str,
        units: str,
        type: type[T],
        *,
        default: Optional[T] = None,
        minimum: Optional[T] = None,
        maximum: Optional[T] = None,
    ):
        if default is not None:
            if minimum is not None and default < minimum:
                raise ValueError(
                    f"Default value {default} is below the minimum of {minimum}"
                )
            if maximum is not None and default > maximum:
                raise ValueError(
                    f"Default value {default} is above the maximum of {maximum}"
                )
            if not np.isfinite(default):
                raise ValueError(f"Default value {default} is not finite")
        self.minimum = minimum
        self.maximum = maximum
        super().__init__(long_name, units, default=default, type=type)

    def transform(self, value: T) -> T:
        if self.minimum is not None and value < self.minimum:
            raise ValueError(f"Value {value} is below the minimum of {self.minimum}")
        if self.maximum is not None and value > self.maximum:
            raise ValueError(f"Value {value} is above the maximum of {self.maximum}")
        if not np.isfinite(value):
            raise ValueError(f"Value {value} is not finite")
        return super().transform(value)


class IntParameter(BoundedParameter[int]):
    def __init__(
        self,
        long_name: str,
        units: str = "",
        *,
        default: Optional[int] = None,
        minimum: Optional[int] = None,
        maximum: Optional[int] = None,
    ):
        super().__init__(
            long_name,
            units,
            type=int,
            default=default,
            minimum=minimum,
            maximum=maximum,
        )


class FloatParameter(BoundedParameter[float]):
    def __init__(
        self,
        long_name: str,
        units: str,
        *,
        default: Optional[float] = None,
        scale_factor: float = 1.0,
        minimum: Optional[float] = None,
        maximum: Optional[float] = None,
    ):
        self.scale_factor = scale_factor
        if default is not None and not np.isfinite(default):
            raise ValueError(f"Default value {default} is not finite")
        super().__init__(
            long_name,
            units,
            type=float,
            default=default,
            minimum=minimum,
            maximum=maximum,
        )

    def transform(self, value: float) -> float:
        if not np.isfinite(value):
            raise ValueError(f"Value {value} is not finite")
        return super().transform(value) * self.scale_factor


class BaseDependency(Base[float, float]):
    def __init__(self, long_name: str, units: str) -> None:
        super().__init__(long_name, units, cast=float)


class InteriorDependency(BaseDependency):
    domain = Domain.INTERIOR


class BottomDependency(BaseDependency):
    domain = Domain.BOTTOM


class SurfaceDependency(BaseDependency):
    domain = Domain.SURFACE


class StandardDependency(BaseDependency):
    def __init__(self, standard_variable: "StandardVariable"):
        super().__init__(standard_variable.long_name, standard_variable.units)
        self.standard_variable = standard_variable
        if standard_variable.domain is None:
            raise ValueError("Standard variable must have a domain")
        self.domain = standard_variable.domain


class SourceValue:
    def __init__(self) -> None:
        self._value: float = 0.0

    def __iadd__(self, value: float) -> "SourceValue":
        self._value += value
        return self

    def __isub__(self, value: float) -> "SourceValue":
        self._value -= value
        return self


class Source:
    def __set_name__(self, owner: type["State"], name: str) -> None:
        self._name = "_" + name

    @overload
    def __get__(self, instance: None, owner: type["State"]) -> "Source": ...
    @overload
    def __get__(self, instance: "State", owner: type["State"]) -> SourceValue: ...
    def __get__(
        self, instance: Optional["State"], owner: type["State"]
    ) -> "Source | SourceValue":
        if instance is None:
            return self
        if not hasattr(instance, self._name):
            setattr(instance, self._name, SourceValue())
        return getattr(instance, self._name)

    def __set__(self, instance: "State", value: SourceValue) -> None:
        if value is not getattr(instance, self._name, None):
            raise Exception("Cannot set source value directly, use += or -= instead")


class State(float):
    source = Source()


class InteriorState(State):
    bottom_flux = Source()
    surface_flux = Source()


class BaseStateVariable(Base[T, float]):
    def __init__(
        self,
        long_name: str,
        units: str,
        *,
        initial_value: float = 0.0,
        cast: Callable[[float], T] = State,
    ) -> None:
        super().__init__(long_name, units, cast=cast, default=initial_value)


class InteriorStateVariable(BaseStateVariable[InteriorState]):
    def __init__(self, long_name: str, units: str, initial_value: float = 0.0) -> None:
        super().__init__(
            long_name, units, cast=InteriorState, initial_value=initial_value
        )

    domain = Domain.INTERIOR


class BottomStateVariable(BaseStateVariable[State]):
    domain = Domain.BOTTOM


class SurfaceStateVariable(BaseStateVariable[State]):
    domain = Domain.SURFACE


class BaseDiagnosticVariable(Base[float, float]):
    domain: Domain

    def __init__(self, long_name: str, units: str) -> None:
        super().__init__(long_name, units, cast=float)

    @overload
    def __get__(
        self, instance: None, owner: type["Model"]
    ) -> "BaseDiagnosticVariable": ...
    @overload
    def __get__(self, instance: "Model", owner: type["Model"]) -> NoReturn: ...
    def __get__(
        self, instance: Optional["Model"], owner: type["Model"]
    ) -> "BaseDiagnosticVariable | NoReturn":
        if instance is None:
            return self
        raise Exception("Diagnostics cannot be read, only written")


class InteriorDiagnosticVariable(BaseDiagnosticVariable):
    domain = Domain.INTERIOR


# Aliases for interior variables
StateVariable = InteriorStateVariable
Dependency = InteriorDependency
DiagnosticVariable = InteriorDiagnosticVariable


class Collection(Generic[T]):
    def __init__(self, type: type[T]) -> None:
        self.type = type

    def __set_name__(self, owner: type["Model"], name: str) -> None:
        self._name = "_" + name

    def __get__(
        self, instance: Optional["Model"], owner: type["Model"]
    ) -> dict[str, T]:
        result = owner.__dict__.get(self._name)
        if result is None:
            result = {}
            for obj in owner._vars:
                if isinstance(obj, self.type):
                    result[obj.name] = obj
            setattr(owner, self._name, result)
        return result


class Model:
    _vars: list["Base[Any, Any]"] = []

    def __init__(self) -> None:
        for obj in self._vars:
            default = obj.default
            if default is not None:
                default = obj.transform(default)
            setattr(self, obj._name, default)

    diagnostic_variables = Collection(BaseDiagnosticVariable)
    state_variables = Collection(BaseStateVariable)
    interior_state_variables = Collection(InteriorStateVariable)
    bottom_state_variables = Collection(BottomStateVariable)
    surface_state_variables = Collection(SurfaceStateVariable)
    dependencies = Collection(BaseDependency)
    parameters = Collection(Parameter)

    def describe(self) -> None:
        collections: dict[str, Mapping[str, Base[Any, Any]]] = {
            "interior state variables": self.interior_state_variables,
            "bottom state variables": self.bottom_state_variables,
            "surface state variables": self.surface_state_variables,
            "diagnostic variables": self.diagnostic_variables,
            "parameters": self.parameters,
            "dependencies": self.dependencies,
        }
        for n, collection in collections.items():
            if collection:
                print("%i %s:" % (len(collection), n))
                for name, obj in collection.items():
                    value = getattr(self, "_" + name)
                    print(f"  {obj.name}: {obj.long_name} = {value} {obj.units}")

    def _collect_sources(
        self, collection: Mapping[str, Base[Any, Any]], attribute: str = "source"
    ) -> np.ndarray:
        sources = []
        for name in collection:
            state: State = getattr(self, name)
            source: SourceValue = getattr(state, attribute)
            sources.append(source._value)
        return np.array(sources)

    @property
    def state(self) -> np.ndarray:
        """Values of the model state variables."""
        return np.array([getattr(self, name) for name in self.state_variables])

    @state.setter
    def state(self, values: Iterable[float]) -> None:
        for name, value in zip(self.state_variables, values):
            setattr(self, name, value)

    @property
    def sources(self) -> np.ndarray:
        return self._collect_sources(self.state_variables)

    @property
    def bottom_fluxes(self) -> np.ndarray:
        return self._collect_sources(self.interior_state_variables, "bottom_flux")

    @property
    def surface_fluxes(self) -> np.ndarray:
        return self._collect_sources(self.interior_state_variables, "surface_flux")

    def reset_sources(self):
        for name in self.state_variables:
            state: State = getattr(self, name)
            state.source._value = 0.0
        for name in self.interior_state_variables:
            interior_state: InteriorState = getattr(self, name)
            interior_state.bottom_flux._value = 0.0
            interior_state.surface_flux._value = 0.0
