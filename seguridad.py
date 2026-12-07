import hashlib
import hmac
from datetime import datetime, timedelta, timezone
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from configuracion import settings

bearer_scheme = HTTPBearer(auto_error=False)


def _clave_jwt() -> str:
    clave = getattr(settings, "JWT_SECRET_KEY", "")
    if not clave:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "estado": "error",
                "mensaje": "Configuración de seguridad incompleta",
                "errores": [{"campo": "JWT_SECRET_KEY", "detalle": "Falta definir JWT_SECRET_KEY en el entorno"}]
            }
        )
    return str(clave)


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def verify_password(plain_password: str, hashed_password: str) -> bool:
    if not hashed_password:
        return False
    return hmac.compare_digest(hash_password(plain_password), hashed_password.strip())


def create_access_token(data: dict) -> str:
    to_encode = data.copy()
    minutos = int(getattr(settings, "ACCESS_TOKEN_EXPIRE_MINUTES", 60))
    algoritmo = getattr(settings, "JWT_ALGORITHM", "HS256")
    expire = datetime.now(timezone.utc) + timedelta(minutes=minutos)
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, _clave_jwt(), algorithm=algoritmo)


def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme)) -> dict:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "estado": "error",
                "mensaje": "Token inválido o ausente",
                "errores": [{"campo": "Authorization", "detalle": "Se requiere un token Bearer válido"}]
            }
        )

    token = credentials.credentials
    algoritmo = getattr(settings, "JWT_ALGORITHM", "HS256")
    try:
        payload = jwt.decode(token, _clave_jwt(), algorithms=[algoritmo])
        user_id = payload.get("sub")
        username = payload.get("username")
        role = payload.get("role")
        if not user_id or not username or not role:
            raise jwt.InvalidTokenError("Payload incompleto")
        return {"id": int(user_id), "username": username, "role": role}
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "estado": "error",
                "mensaje": "Token expirado",
                "errores": [{"campo": "token", "detalle": "El token ha caducado, inicie sesión nuevamente"}]
            }
        )
    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "estado": "error",
                "mensaje": "Token inválido o ausente",
                "errores": [{"campo": "token", "detalle": "No se pudo verificar el token proporcionado"}]
            }
        )


def require_role(*allowed_roles: str):
    def role_checker(current_user: dict = Depends(get_current_user)) -> dict:
        if current_user["role"] not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "estado": "error",
                    "mensaje": "Usuario sin permisos",
                    "errores": [
                        {
                            "campo": "role",
                            "detalle": f"Se requiere rol {', '.join(allowed_roles)} para acceder a este recurso"
                        }
                    ]
                }
            )
        return current_user
    return role_checker