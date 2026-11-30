from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from sklearn.metrics import accuracy_score, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
import json
import os
import jwt
import numpy as np
import pymysql

load_dotenv()

CLAVE = os.getenv("CLAVE_OCULTA", "clave_por_defecto_desarrollo_123456")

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

app = FastAPI(title="API SVM")
seguridad = HTTPBearer()


def obtener_conexion():
  try:
    return pymysql.connect(**DB_CONFIG)
  except pymysql.MySQLError:
    raise HTTPException(503, "No se pudo conectar a la base de datos")


class Credenciales(BaseModel):
  usuario: str
  password: str


class DatosSVM(BaseModel):
  tipo: str = "clasificacion"
  X: list[list[float]] = Field(..., min_length=4)
  y: list[float | int | str] = Field(..., min_length=4)
  kernel: str = "rbf"
  C: float = Field(default=1.0, gt=0)

#----------------------------------------------------
#   ingresar sesion
#----------------------------------------------------
@app.post("/login")
def login(datos: Credenciales):
  conexion = obtener_conexion()
  try:
    with conexion.cursor() as cursor:
      cursor.execute(
          "SELECT id, nombre_usuario, rol FROM usuarios "
          "WHERE nombre_usuario = %s AND password_hash = SHA2(%s, 256)",
          (datos.usuario, datos.password),
      )
      fila = cursor.fetchone()
  finally:
    conexion.close()

  if not fila:
    raise HTTPException(401, "Credenciales incorrectas")

  token = jwt.encode(
      {
          "usuario_id": fila["id"],
          "usuario": fila["nombre_usuario"],
          "rol": fila["rol"],
          "exp": datetime.now(timezone.utc) + timedelta(minutes=TOKEN_MINUTOS),
      },
      CLAVE,
      algorithm=ALGORITMO,
  )
  return {"access_token": token, "token_type": "bearer", "rol": fila["rol"]}

#-----------------------------------------------
#   verificar token
#-----------------------------------------------
def verificar_token(
    credenciales: HTTPAuthorizationCredentials = Depends(seguridad),
):
  try:
    return jwt.decode(
        credenciales.credentials,
        CLAVE,
        algorithms=[ALGORITMO]
    )
  except jwt.InvalidTokenError:
    raise HTTPException(401, "Token inválido o vencido")


def requiere_rol(*roles):
  def verificar(usuario=Depends(verificar_token)):
    if usuario.get("rol") not in roles:
      raise HTTPException(403, "No tiene permisos")
    return usuario

  return verificar


solo_admin = requiere_rol("admin")
cualquier_usuario = requiere_rol("admin", "usuario")

#-------------------------------------------------------------
#   clasificar analisis
#-------------------------------------------------------------
@app.post("/svm/ejecutar")
def ejecutar_svm(datos: DatosSVM, usuario=Depends(cualquier_usuario)):
  if len(datos.X) != len(datos.y):
    raise HTTPException(400, "X e y deben tener la misma cantidad de filas")
  if datos.kernel not in ("linear", "poly", "rbf", "sigmoid"):
    raise HTTPException(400, "Kernel no válido")

  X_escalado = StandardScaler().fit_transform(np.array(datos.X, dtype=float))

  if datos.tipo == "clasificacion":
    y_arr = np.array(datos.y)
    if len(np.unique(y_arr)) < 2:
      raise HTTPException(400, "Se necesitan al menos 2 clases para clasificar")
    modelo = SVC(kernel=datos.kernel, C=datos.C)
    modelo.fit(X_escalado, y_arr)
    predicciones = modelo.predict(X_escalado).tolist()
    metrica = {
        "exactitud": round(float(accuracy_score(y_arr, predicciones)), 4)
    }
    vectores_soporte = int(np.sum(modelo.n_support_))
  elif datos.tipo == "regresion":
    y_arr = np.array(datos.y, dtype=float)
    modelo = SVR(kernel=datos.kernel, C=datos.C)
    modelo.fit(X_escalado, y_arr)
    predicciones = [
        round(float(v), 4) for v in modelo.predict(X_escalado).tolist()
    ]
    metrica = {"r2": round(float(r2_score(y_arr, predicciones)), 4)}
    vectores_soporte = int(len(modelo.support_))
  else:
    raise HTTPException(
        400, "El tipo debe ser 'clasificacion' o 'regresion'"
    )

  resultados = {
      "tipo": datos.tipo,
      "kernel": datos.kernel,
      "vectores_soporte": vectores_soporte,
      "metricas": metrica,
      "predicciones": predicciones,
  }

  conexion = obtener_conexion()
  try:
    with conexion.cursor() as cursor:
      cursor.execute(
          "INSERT INTO analisis_svm "
          "(usuario_id, nombre_usuario, tipo_modelo, parametros_json, datos_entrada_json, resultados_json) "
          "VALUES (%s, %s, %s, %s, %s, %s)",
          (
              usuario["usuario_id"],
              usuario["usuario"],
              datos.tipo,
              json.dumps({"kernel": datos.kernel, "C": datos.C}),
              json.dumps({"X": datos.X, "y": datos.y}),
              json.dumps(resultados),
          ),
      )
      conexion.commit()
      id_analisis = cursor.lastrowid
  finally:
    conexion.close()

  return {
      "estado": "success",
      "mensaje": "Análisis SVM realizado correctamente",
      "resultados": {"id": id_analisis, **resultados},
  }

#----------------------------------------------------
#   listar analisis
#----------------------------------------------------

@app.get("/analisis")
def listar_analisis(usuario=Depends(cualquier_usuario)):
  conexion = obtener_conexion()
  try:
    with conexion.cursor() as cursor:
      if usuario["rol"] == "admin":
        cursor.execute(
            "SELECT id, nombre_usuario, tipo_modelo, resultados_json, ejecutado_en "
            "FROM analisis_svm ORDER BY id DESC"
        )
      else:
        cursor.execute(
            "SELECT id, nombre_usuario, tipo_modelo, resultados_json, ejecutado_en "
            "FROM analisis_svm WHERE usuario_id = %s ORDER BY id DESC",
            (usuario["usuario_id"],),
        )
      filas = cursor.fetchall()
  finally:
    conexion.close()

  return {
      "estado": "success",
      "mensaje": "Registros obtenidos",
      "resultados": filas,
  }

#--------------------------------------------------------
#   eliminar analisis
#--------------------------------------------------------
@app.delete("/analisis/{analisis_id}")
def borrar_analisis(analisis_id: int, usuario=Depends(solo_admin)):
  conexion = obtener_conexion()
  try:
    with conexion.cursor() as cursor:
      cursor.execute("DELETE FROM analisis_svm WHERE id = %s", (analisis_id,))
      conexion.commit()
      afectados = cursor.rowcount
  finally:
    conexion.close()

  if afectados == 0:
    raise HTTPException(404, "Registro no encontrado")

  return {
      "estado": "success",
      "mensaje": "Registro eliminado",
      "resultados": {"id": analisis_id},
  }