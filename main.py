import os
from datetime import datetime, timedelta, timezone

import jwt
import pymysql
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Configuración (todo viene del archivo .env)
# ---------------------------------------------------------------------------
load_dotenv()

CLAVE = os.getenv("CLAVE_OCULTA")
if not CLAVE:
    raise RuntimeError("Falta CLAVE_OCULTA en el archivo .env")

ALGORITMO = "HS256"
TOKEN_MINUTOS = int(os.getenv("TOKEN_MINUTOS", "60"))

DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", "3306")),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD"),
    "database": os.getenv("DB_NAME"),
    "cursorclass": pymysql.cursors.DictCursor,
}

app = FastAPI(title="API Biblioteca Segura")
seguridad = HTTPBearer()


def obtener_conexion():
    try:
        return pymysql.connect(**DB_CONFIG)
    except pymysql.MySQLError:
        raise HTTPException(503, "No se pudo conectar a la base de datos")


class Credenciales(BaseModel):
    usuario: str
    password: str


# ---------------------------------------------------------------------------
# 1. AUTENTICACIÓN
# ---------------------------------------------------------------------------
@app.post("/login")
def login(datos: Credenciales):
    conexion = obtener_conexion()
    try:
        with conexion.cursor() as cursor:
            # La contraseña se compara hasheada con SHA2-256, igual que en la BD
            cursor.execute(
                "SELECT nombre_usuario, rol FROM usuario "
                "WHERE nombre_usuario = %s AND password = SHA2(%s, 256)",
                (datos.usuario, datos.password),
            )
            fila = cursor.fetchone()
    finally:
        conexion.close()

    if not fila:
        raise HTTPException(401, "Credenciales incorrectas")

    token = jwt.encode(
        {
            "usuario": fila["nombre_usuario"],
            "rol": fila["rol"],
            "exp": datetime.now(timezone.utc) + timedelta(minutes=TOKEN_MINUTOS),
        },
        CLAVE,
        algorithm=ALGORITMO,
    )
    return {"access_token": token, "token_type": "bearer", "rol": fila["rol"]}


# ---------------------------------------------------------------------------
# 2. VERIFICAR TOKEN
# ---------------------------------------------------------------------------
def verificar_token(
    credenciales: HTTPAuthorizationCredentials = Depends(seguridad),
):
    try:
        return jwt.decode(credenciales.credentials, CLAVE, algorithms=[ALGORITMO])
    except jwt.InvalidTokenError:
        raise HTTPException(401, "Token inválido o vencido")


# ---------------------------------------------------------------------------
# 3. VERIFICAR ROL
# ---------------------------------------------------------------------------
def requiere_roles(*roles_permitidos: str):
    """Devuelve una dependencia que solo deja pasar a los roles indicados."""

    def verificador(usuario=Depends(verificar_token)):
        if usuario.get("rol") not in roles_permitidos:
            raise HTTPException(403, "No tiene permisos")
        return usuario

    return verificador


# El admin tiene acceso a todos los endpoints
solo_admin = requiere_roles("admin")
lector_o_admin = requiere_roles("lector", "admin")
bibliotecario_o_admin = requiere_roles("bibliotecario", "admin")


def mensaje(usuario: dict) -> dict:
    return {"usuario": usuario['usuario'], "rol": usuario['rol']}


# ---------------------------------------------------------------------------
# 4. ENDPOINTS POR ROL
# ---------------------------------------------------------------------------
# Lector (+ admin)
@app.get("/lector/panel")
def panel_lector(usuario=Depends(lector_o_admin)):
    return mensaje(usuario)


# Bibliotecario (+ admin) - dos endpoints
@app.get("/bibliotecario/prestamos")
def prestamos(usuario=Depends(bibliotecario_o_admin)):
    return mensaje(usuario)


@app.get("/bibliotecario/inventario")
def inventario(usuario=Depends(bibliotecario_o_admin)):
    return mensaje(usuario)


# Solo admin
@app.get("/admin/panel")
def panel_admin(usuario=Depends(solo_admin)):
    return mensaje(usuario)
