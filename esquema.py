from typing import List, Optional, Union, Literal
from pydantic import BaseModel, Field, model_validator


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=50, description="Nombre de usuario")
    password: str = Field(..., min_length=4, max_length=100, description="Contraseña del usuario")


class UserCreate(BaseModel):
    username: str = Field(..., min_length=3, max_length=50)
    email: str = Field(
        ...,
        min_length=5,
        max_length=120,
        pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$",
        description="Correo electrónico válido"
    )
    password: str = Field(..., min_length=6, max_length=100)
    role: str = Field(default="usuario", pattern="^(administrador|usuario)$")

class RegistroRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=50)
    email: str = Field(
        ...,
        min_length=5,
        max_length=120,
        pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$",
        description="Correo electrónico válido"
    )
    password: str = Field(..., min_length=6, max_length=100)

class UserUpdate(BaseModel):
    email: Optional[str] = Field(
        default=None,
        min_length=5,
        max_length=120,
        pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$"
    )
    role: Optional[str] = Field(default=None, pattern="^(administrador|usuario)$")
    is_active: Optional[bool] = Field(default=None)

    @model_validator(mode="after")
    def validar_al_menos_un_campo(self):
        if self.email is None and self.role is None and self.is_active is None:
            raise ValueError("Debes enviar al menos un campo para actualizar (email, role o is_active)")
        return self


class SvmClasificacionRequest(BaseModel):
    X_train: List[List[float]] = Field(
        ...,
        min_length=4,
        description="Matriz de características de entrenamiento (mínimo 4 filas)"
    )
    y_train: List[Union[int, str]] = Field(
        ...,
        min_length=4,
        description="Etiquetas de clase correspondientes a X_train"
    )
    X_predict: List[List[float]] = Field(
        ...,
        min_length=1,
        description="Nuevas observaciones a clasificar (mínimo 1 fila)"
    )
    kernel: Literal["linear", "rbf", "poly", "sigmoid"] = Field(
        default="rbf",
        description="Kernel de la máquina de vectores de soporte"
    )
    C: float = Field(
        default=1.0,
        gt=0.0,
        le=1000.0,
        description="Parámetro de regularización C (> 0)"
    )
    gamma: Union[Literal["scale", "auto"], float] = Field(
        default="scale",
        description="Coeficiente gamma ('scale', 'auto' o número > 0)"
    )
    escalar_datos: bool = Field(
        default=True,
        description="Aplica StandardScaler antes de entrenar el modelo SVM"
    )

    @model_validator(mode="after")
    def validar_dimensiones_y_clases(self):
        if len(self.X_train) != len(self.y_train):
            raise ValueError("X_train e y_train deben tener la misma cantidad de observaciones")

        if not self.X_train or not self.X_train[0]:
            raise ValueError("Cada observación en X_train debe tener al menos 1 característica")

        num_features = len(self.X_train[0])

        for idx, fila in enumerate(self.X_train):
            if len(fila) != num_features:
                raise ValueError(f"La fila {idx} de X_train no tiene {num_features} características")

        for idx, fila in enumerate(self.X_predict):
            if len(fila) != num_features:
                raise ValueError(f"La fila {idx} de X_predict no tiene {num_features} características")

        if len(set(self.y_train)) < 2:
            raise ValueError("Se requieren al menos 2 clases distintas en y_train para clasificar")

        if isinstance(self.gamma, (int, float)) and not isinstance(self.gamma, bool):
            if self.gamma <= 0:
                raise ValueError("El parámetro gamma numérico debe ser mayor que 0")

        return self


class SvmPrediccionRequest(BaseModel):
    X_train: List[List[float]] = Field(
        ...,
        min_length=4,
        description="Matriz de características de entrenamiento para SVR (mínimo 4 filas)"
    )
    y_train: List[float] = Field(
        ...,
        min_length=4,
        description="Valores numéricos continuos objetivo correspondientes a X_train"
    )
    X_predict: List[List[float]] = Field(
        ...,
        min_length=1,
        description="Nuevas observaciones para estimar valor continuo"
    )
    kernel: Literal["linear", "rbf", "poly", "sigmoid"] = Field(
        default="rbf",
        description="Kernel para SVR"
    )
    C: float = Field(
        default=1.0,
        gt=0.0,
        le=1000.0,
        description="Parámetro de regularización C (> 0)"
    )
    epsilon: float = Field(
        default=0.1,
        gt=0.0,
        le=100.0,
        description="Margen epsilon en SVR (> 0)"
    )
    escalar_datos: bool = Field(
        default=True,
        description="Aplica StandardScaler antes de entrenar el modelo SVR"
    )

    @model_validator(mode="after")
    def validar_dimensiones_svr(self):
        if len(self.X_train) != len(self.y_train):
            raise ValueError("X_train e y_train deben tener la misma cantidad de observaciones")

        if not self.X_train or not self.X_train[0]:
            raise ValueError("Cada observación debe tener al menos 1 característica")

        num_features = len(self.X_train[0])

        for idx, fila in enumerate(self.X_train):
            if len(fila) != num_features:
                raise ValueError(f"La fila {idx} de X_train no tiene {num_features} características")

        for idx, fila in enumerate(self.X_predict):
            if len(fila) != num_features:
                raise ValueError(f"La fila {idx} de X_predict no tiene {num_features} características")

        return self
    
