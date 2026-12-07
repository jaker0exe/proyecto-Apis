import pymysql
from pymysql.cursors import DictCursor
from fastapi import HTTPException, status
from configuracion import settings


def get_db_connection():
    try:
        connection = pymysql.connect(
            host=settings.DB_HOST,
            port=int(getattr(settings, "DB_PORT", 3306)),
            user=settings.DB_USER,
            password=settings.DB_PASSWORD,
            database=settings.DB_NAME,
            cursorclass=DictCursor,
            autocommit=True,
            connect_timeout=10
        )
        return connection
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "estado": "error",
                "mensaje": "Error de conexión con la base de datos",
                "errores": [{"campo": "database", "detalle": str(exc)}]
            }
        )