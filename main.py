import json
import pymysql
from typing import Optional
from fastapi import FastAPI, HTTPException, Depends, Request, status
from fastapi.responses import JSONResponse, FileResponse
from fastapi.exceptions import RequestValidationError
from basedatos import get_db_connection
from esquema import (
    LoginRequest,
    UserCreate,
    UserUpdate,
    SvmClasificacionRequest,
    SvmPrediccionRequest,
    RegistroRequest,
)
from seguridad import (
    verify_password,
    hash_password,
    create_access_token,
    get_current_user,
    require_role,
)
from servicio_svm import ejecutar_clasificacion_svm, ejecutar_prediccion_svr

app = FastAPI(
    title="API REST - Máquinas de Vectores de Soporte (SVM)",
    description="Servicio para clasificación y predicción mediante SVM con autenticación JWT.",
    version="1.0.0"
)

TABLAS_PERMITIDAS_AUTO_INCREMENT = {"usuarios", "analisis_svm"}


def _reajustar_auto_increment(cursor, tabla: str):
    if tabla not in TABLAS_PERMITIDAS_AUTO_INCREMENT:
        raise ValueError(f"Tabla no permitida para reajustar AUTO_INCREMENT: {tabla}")
    cursor.execute(f"SELECT COALESCE(MAX(id), 0) + 1 AS siguiente_id FROM {tabla}")
    fila = cursor.fetchone()
    siguiente_id = int(fila["siguiente_id"]) if fila and fila["siguiente_id"] else 1
    cursor.execute(f"ALTER TABLE {tabla} AUTO_INCREMENT = {siguiente_id}")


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
                "SELECT id, nombre, contrasena_hash, rol, activo FROM usuarios WHERE nombre = %s",
                (credentials.username,)
            )
            user = cursor.fetchone()
    finally:
        conn.close()

    if not user or not verify_password(credentials.password, user["contrasena_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "estado": "error",
                "mensaje": "Credenciales incorrectas",
                "errores": [{"campo": "credenciales", "detalle": "Usuario o contraseña inválidos"}]
            }
        )

    if not user["activo"]:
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
        "username": user["nombre"],
        "role": user["rol"]
    })

    return {
        "estado": "success",
        "mensaje": "Inicio de sesión exitoso",
        "resultados": {
            "access_token": token,
            "token_type": "bearer",
            "usuario": {
                "id": user["id"],
                "username": user["nombre"],
                "role": user["rol"]
            }
        }
    }

@app.post("/registro", status_code=status.HTTP_201_CREATED, tags=["Autenticación"])
def registrar_usuario(nuevo: RegistroRequest):
    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT id, nombre, correo FROM usuarios WHERE nombre = %s OR correo = %s",
                (nuevo.username, nuevo.email)
            )
            existente = cursor.fetchone()
            if existente:
                errores = []
                if existente["nombre"] == nuevo.username:
                    errores.append({"campo": "username", "detalle": "Ese nombre de usuario ya está en uso"})
                if existente["correo"] == nuevo.email:
                    errores.append({"campo": "email", "detalle": "Ese correo electrónico ya está registrado"})
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail={
                        "estado": "error",
                        "mensaje": "No se pudo completar el registro: datos duplicados",
                        "errores": errores
                    }
                )

            cursor.execute(
                "INSERT INTO usuarios (nombre, correo, contrasena_hash, rol, activo) VALUES (%s, %s, %s, %s, %s)",
                (nuevo.username, nuevo.email, hash_password(nuevo.password), "usuario", 1)
            )
            nuevo_id = cursor.lastrowid
    except HTTPException:
        raise
    except pymysql.IntegrityError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "estado": "error",
                "mensaje": "No se pudo completar el registro: datos duplicados",
                "errores": [{"campo": "username/email", "detalle": "Ya existe un usuario con esos datos"}]
            }
        )
    finally:
        conn.close()

    return {
        "estado": "success",
        "mensaje": "Cuenta creada correctamente. Ya puedes iniciar sesión.",
        "resultados": {
            "id": nuevo_id,
            "username": nuevo.username,
            "email": nuevo.email,
            "role": "usuario"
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
            cursor.execute(
                "SELECT id, nombre AS username, correo AS email, rol AS role, activo AS is_active, fecha_creacion AS created_at FROM usuarios"
            )
            users = cursor.fetchall()
            for u in users:
                u["is_active"] = bool(u["is_active"])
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
            cursor.execute(
                "SELECT id FROM usuarios WHERE nombre = %s OR correo = %s",
                (nuevo.username, nuevo.email)
            )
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
                "INSERT INTO usuarios (nombre, correo, contrasena_hash, rol) VALUES (%s, %s, %s, %s)",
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


@app.put("/admin/users/{user_id}", tags=["Administración"])
def actualizar_usuario(
    user_id: int,
    datos: UserUpdate,
    admin_user: dict = Depends(require_role("administrador"))
):
    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT id, nombre, correo, rol, activo FROM usuarios WHERE id = %s",
                (user_id,)
            )
            usuario_existente = cursor.fetchone()
            if not usuario_existente:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail={
                        "estado": "error",
                        "mensaje": "Registro inexistente",
                        "errores": [{"campo": "user_id", "detalle": "No existe el usuario indicado"}]
                    }
                )

            if datos.email is not None:
                cursor.execute(
                    "SELECT id FROM usuarios WHERE correo = %s AND id != %s",
                    (datos.email, user_id)
                )
                if cursor.fetchone():
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail={
                            "estado": "error",
                            "mensaje": "El correo ya está en uso",
                            "errores": [{"campo": "email", "detalle": "Correo duplicado"}]
                        }
                    )

            nuevo_correo = datos.email if datos.email is not None else usuario_existente["correo"]
            nuevo_rol = datos.role if datos.role is not None else usuario_existente["rol"]
            nuevo_activo = int(datos.is_active) if datos.is_active is not None else usuario_existente["activo"]

            cursor.execute(
                "UPDATE usuarios SET correo = %s, rol = %s, activo = %s WHERE id = %s",
                (nuevo_correo, nuevo_rol, nuevo_activo, user_id)
            )
    finally:
        conn.close()

    return {
        "estado": "success",
        "mensaje": "Usuario actualizado correctamente",
        "resultados": {
            "id": user_id,
            "username": usuario_existente["nombre"],
            "email": nuevo_correo,
            "role": nuevo_rol,
            "is_active": bool(nuevo_activo)
        }
    }


@app.delete("/admin/users/{user_id}", tags=["Administración"])
def eliminar_usuario(
    user_id: int,
    admin_user: dict = Depends(require_role("administrador"))
):
    if admin_user["id"] == user_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "estado": "error",
                "mensaje": "Operación no permitida",
                "errores": [{"campo": "user_id", "detalle": "No puedes eliminar tu propio usuario administrador"}]
            }
        )

    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute("SELECT id FROM usuarios WHERE id = %s", (user_id,))
            if not cursor.fetchone():
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail={
                        "estado": "error",
                        "mensaje": "Registro inexistente",
                        "errores": [{"campo": "user_id", "detalle": "No existe el usuario indicado"}]
                    }
                )

            cursor.execute("DELETE FROM analisis_svm WHERE usuario_id = %s", (user_id,))
            cursor.execute("DELETE FROM usuarios WHERE id = %s", (user_id,))
            _reajustar_auto_increment(cursor, "analisis_svm")
            _reajustar_auto_increment(cursor, "usuarios")
    finally:
        conn.close()

    return {
        "estado": "success",
        "mensaje": "Usuario eliminado correctamente",
        "resultados": {"id_eliminado": user_id}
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
                INSERT INTO analisis_svm (
                    usuario_id, tipo_analisis, kernel, valor_c, valor_gamma,
                    datos_entrada, datos_resultado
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
        analysis_type="clasificacion",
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
        analysis_type="prediccion",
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
                        "SELECT * FROM analisis_svm WHERE usuario_id = %s ORDER BY fecha_creacion DESC",
                        (user_id,)
                    )
                else:
                    cursor.execute("SELECT * FROM analisis_svm ORDER BY fecha_creacion DESC")
            else:
                cursor.execute(
                    "SELECT * FROM analisis_svm WHERE usuario_id = %s ORDER BY fecha_creacion DESC",
                    (current_user["id"],)
                )

            registros = cursor.fetchall()
            for reg in registros:
                reg["id"] = reg["id"]
                reg["user_id"] = reg["usuario_id"]
                reg["analysis_type"] = reg["tipo_analisis"]
                reg["c_value"] = reg["valor_c"]
                reg["created_at"] = str(reg["fecha_creacion"])
                raw_in = reg["datos_entrada"]
                raw_out = reg["datos_resultado"]
                reg["input_data"] = json.loads(raw_in) if isinstance(raw_in, str) else raw_in
                reg["results_data"] = json.loads(raw_out) if isinstance(raw_out, str) else raw_out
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
            cursor.execute("SELECT id, usuario_id FROM analisis_svm WHERE id = %s", (analisis_id,))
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

            if current_user["role"] != "administrador" and registro["usuario_id"] != current_user["id"]:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail={
                        "estado": "error",
                        "mensaje": "Usuario sin permisos",
                        "errores": [{"campo": "analisis_id", "detalle": "Solo puedes eliminar tus propios análisis"}]
                    }
                )

            cursor.execute("DELETE FROM analisis_svm WHERE id = %s", (analisis_id,))
            _reajustar_auto_increment(cursor, "analisis_svm")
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