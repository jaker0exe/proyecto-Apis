import pymysql
from pymysql.cursors import DictCursor
from fastapi import HTTPException
from configuracion import settings

def get_db_connection():
    try:
        connection = pymysql.connect(
            host=settings.DB_HOST,
            port=settings.DB_PORT,
            user=settings.DB_USER,
            password=settings.DB_PASSWORD,
            database=settings.DB_NAME,
            cursorclass=DictCursor,
            autocommit=True
        )
        return connection
    except Exception:
        raise HTTPException(
            status_code=503,
            detail={
                "estado": "error",
                "mensaje": "Error de conexión con la base de datos",
                "errores": [{"campo": "database", "detalle": "No se pudo conectar con el servidor MySQL"}]
            }
        )