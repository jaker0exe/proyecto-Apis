import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env", override=True)


def _leer_entero(nombre: str, defecto: int) -> int:
    valor = os.getenv(nombre)
    if valor is None or valor.strip() == "":
        return defecto
    return int(valor.strip())


class Settings:
    DB_HOST: str = os.getenv("DB_HOST", "localhost").strip()
    DB_PORT: int = _leer_entero("DB_PORT", 3306)
    DB_USER: str = os.getenv("DB_USER", "root").strip()
    DB_PASSWORD: str = os.getenv("DB_PASSWORD", "").strip()
    DB_NAME: str = os.getenv("DB_NAME", "api_svm_db").strip()

    JWT_SECRET_KEY: str = os.getenv("JWT_SECRET_KEY", "").strip()
    JWT_ALGORITHM: str = os.getenv("JWT_ALGORITHM", "HS256").strip()
    ACCESS_TOKEN_EXPIRE_MINUTES: int = _leer_entero("ACCESS_TOKEN_EXPIRE_MINUTES", 60)


settings = Settings()