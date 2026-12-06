from fastapi import FastAPI, HTTPException, Depends, Request, status
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from basedatos import get_db_connection
from esquema import LoginRequest, UserCreate
from fastapi.responses import FileResponse
from seguridad import (
    verify_password,
    hash_password,
    create_access_token,
    get_current_user,
    require_role,
)
import json
from typing import Optional
from fastapi import Depends, HTTPException, status
from esquema import SvmClasificacionRequest, SvmPrediccionRequest
from servicio_svm import ejecutar_clasificacion_svm, ejecutar_prediccion_svr

app = FastAPI(
    title="API REST - Máquinas de Vectores de Soporte (SVM)",
    description="Servicio para clasificación y predicción mediante SVM con autenticación JWT.",
    version="1.0.0"
)

# Estandarización de respuestas de error HTTP
@app.exception_handler(HTTPException)
async def custom_http_exception_handler(request: Request, exc: HTTPException):
    if isinstance(exc.detail, dict) and "estado" in exc.detail:
        return JSONResponse(status_code=exc.status_code, content=exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "estado": "error",
            "mensaje": str(exc.detail),
            "errores": []
        }
    )

# Estandarización de errores de validación Pydantic
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    errores = [
        {
            "campo": ".".join(str(loc) for loc in err["loc"] if loc != "body"),
            "detalle": err["msg"]
        }
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "estado": "error",
            "mensaje": "Los datos enviados son incorrectos",
            "errores": errores
        }
    )

@app.post("/login", tags=["Autenticación"])
def login(credentials: LoginRequest):
    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT id, username, password_hash, role, is_active FROM users WHERE username = %s",
                (credentials.username,)
            )
            user = cursor.fetchone()
    finally:
        conn.close()

    if not user or not verify_password(credentials.password, user["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "estado": "error",
                "mensaje": "Credenciales incorrectas",
                "errores": [{"campo": "credenciales", "detalle": "Usuario o contraseña inválidos"}]
            }
        )

    if not user["is_active"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "estado": "error",
                "mensaje": "Usuario inactivo",
                "errores": [{"campo": "username", "detalle": "La cuenta está deshabilitada"}]
            }
        )

    token = create_access_token({
        "sub": str(user["id"]),
        "username": user["username"],
        "role": user["role"]
    })

    return {
        "estado": "success",
        "mensaje": "Inicio de sesión exitoso",
        "resultados": {
            "access_token": token,
            "token_type": "bearer",
            "usuario": {
                "id": user["id"],
                "username": user["username"],
                "role": user["role"]
            }
        }
    }

@app.get("/perfil", tags=["Usuarios"])
def obtener_perfil(current_user: dict = Depends(get_current_user)):
    return {
        "estado": "success",
        "mensaje": "Perfil obtenido correctamente",
        "resultados": current_user
    }

@app.get("/admin/users", tags=["Administración"])
def listar_usuarios(admin_user: dict = Depends(require_role("administrador"))):
    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute("SELECT id, username, email, role, is_active, created_at FROM users")
            users = cursor.fetchall()
            for u in users:
                u["created_at"] = str(u["created_at"])
    finally:
        conn.close()

    return {
        "estado": "success",
        "mensaje": "Usuarios obtenidos correctamente",
        "resultados": {"usuarios": users}
    }

@app.post("/admin/users", status_code=status.HTTP_201_CREATED, tags=["Administración"])
def crear_usuario(nuevo: UserCreate, admin_user: dict = Depends(require_role("administrador"))):
    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute("SELECT id FROM users WHERE username = %s OR email = %s", (nuevo.username, nuevo.email))
            if cursor.fetchone():
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={
                        "estado": "error",
                        "mensaje": "El usuario o correo ya existe",
                        "errores": [{"campo": "username/email", "detalle": "Registro duplicado"}]
                    }
                )
            cursor.execute(
                "INSERT INTO users (username, email, password_hash, role) VALUES (%s, %s, %s, %s)",
                (nuevo.username, nuevo.email, hash_password(nuevo.password), nuevo.role)
            )
            nuevo_id = cursor.lastrowid
    finally:
        conn.close()

    return {
        "estado": "success",
        "mensaje": "Usuario creado correctamente",
        "resultados": {"id": nuevo_id, "username": nuevo.username, "role": nuevo.role}
    }

def _guardar_analisis_bd(
    user_id: int,
    analysis_type: str,
    kernel: str,
    c_value: float,
    gamma_value: str,
    input_obj: dict,
    results_obj: dict
) -> int:
    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO svm_analyses (
                    user_id, analysis_type, kernel, c_value, gamma_value,
                    input_data, results_data
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    user_id,
                    analysis_type,
                    kernel,
                    c_value,
                    gamma_value,
                    json.dumps(input_obj),
                    json.dumps(results_obj),
                )
            )
            return cursor.lastrowid
    finally:
        conn.close()


@app.post("/svm/clasificar", tags=["SVM"])
def clasificar_svm(
    payload: SvmClasificacionRequest,
    current_user: dict = Depends(get_current_user)
):
    resultados = ejecutar_clasificacion_svm(payload)
    analisis_id = _guardar_analisis_bd(
        user_id=current_user["id"],
        analysis_type="classification",
        kernel=payload.kernel,
        c_value=payload.C,
        gamma_value=str(payload.gamma),
        input_obj=payload.model_dump(),
        results_obj=resultados
    )
    return {
        "estado": "success",
        "mensaje": "Clasificación SVM realizada correctamente",
        "resultados": {
            "id_analisis": analisis_id,
            **resultados
        }
    }


@app.post("/svm/predecir", tags=["SVM"])
def predecir_svm(
    payload: SvmPrediccionRequest,
    current_user: dict = Depends(get_current_user)
):
    resultados = ejecutar_prediccion_svr(payload)
    analisis_id = _guardar_analisis_bd(
        user_id=current_user["id"],
        analysis_type="prediction",
        kernel=payload.kernel,
        c_value=payload.C,
        gamma_value="scale",
        input_obj=payload.model_dump(),
        results_obj=resultados
    )
    return {
        "estado": "success",
        "mensaje": "Predicción SVR realizada correctamente",
        "resultados": {
            "id_analisis": analisis_id,
            **resultados
        }
    }


@app.get("/svm/historial", tags=["SVM"])
def consultar_historial(
    user_id: Optional[int] = None,
    current_user: dict = Depends(get_current_user)
):
    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            if current_user["role"] == "administrador":
                if user_id is not None:
                    cursor.execute(
                        "SELECT * FROM svm_analyses WHERE user_id = %s ORDER BY created_at DESC",
                        (user_id,)
                    )
                else:
                    cursor.execute("SELECT * FROM svm_analyses ORDER BY created_at DESC")
            else:
                cursor.execute(
                    "SELECT * FROM svm_analyses WHERE user_id = %s ORDER BY created_at DESC",
                    (current_user["id"],)
                )

            registros = cursor.fetchall()
            for reg in registros:
                reg["created_at"] = str(reg["created_at"])
                if isinstance(reg["input_data"], str):
                    reg["input_data"] = json.loads(reg["input_data"])
                if isinstance(reg["results_data"], str):
                    reg["results_data"] = json.loads(reg["results_data"])
    finally:
        conn.close()

    return {
        "estado": "success",
        "mensaje": "Historial obtenido correctamente",
        "resultados": {"total": len(registros), "analisis": registros}
    }


@app.delete("/svm/historial/{analisis_id}", tags=["SVM"])
def eliminar_analisis(
    analisis_id: int,
    current_user: dict = Depends(get_current_user)
):
    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute("SELECT id, user_id FROM svm_analyses WHERE id = %s", (analisis_id,))
            registro = cursor.fetchone()
            if not registro:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail={
                        "estado": "error",
                        "mensaje": "Registro inexistente",
                        "errores": [{"campo": "analisis_id", "detalle": "No existe el análisis indicado"}]
                    }
                )

            if current_user["role"] != "administrador" and registro["user_id"] != current_user["id"]:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail={
                        "estado": "error",
                        "mensaje": "Usuario sin permisos",
                        "errores": [{"campo": "analisis_id", "detalle": "Solo puedes eliminar tus propios análisis"}]
                    }
                )

            cursor.execute("DELETE FROM svm_analyses WHERE id = %s", (analisis_id,))
    finally:
        conn.close()

    return {
        "estado": "success",
        "mensaje": "Análisis eliminado correctamente",
        "resultados": {"id_eliminado": analisis_id}
    }

@app.get("/", include_in_schema=False)
def servir_interfaz():
    return FileResponse("index.html")