# API REST - Máquinas de Vectores de Soporte (SVM)

Servicio web desarrollado con **FastAPI** y **scikit-learn** para ejecutar modelos de clasificación (**SVC**) y regresión/predicción (**SVR**), con autenticación **JWT**, control de acceso basado en roles (**RBAC**: `administrador` y `usuario`), persistencia en **MySQL** e interfaz web integrada.

## Características principales

- **Autenticación y roles (JWT + RBAC):** inicio de sesión mediante `POST /login` con contraseñas verificadas por hash `SHA-256` y tokens Bearer.
- **Gestión de usuarios (solo `administrador`):** listar y crear usuarios en la tabla `usuarios`.
- **Modelos SVM (`scikit-learn`):**
  - Clasificación (`SVC`) en `POST /svm/clasificar` con soporte de `StandardScaler`, kernels (`linear`, `rbf`, `poly`, `sigmoid`), `C` y `gamma`.
  - Predicción (`SVR`) en `POST /svm/predecir` con soporte de `StandardScaler`, kernels, `C` y `epsilon`.
- **Historial persistente:** registro de entradas, parámetros y resultados en la tabla `analisis_svm`, con consulta filtrada por rol y eliminación controlada.
- **Interfaz web:** disponible en `/` (`index.html`) y documentación interactiva en `/docs`.

## Estructura del proyecto

```text
proyecto/
├── basedatos.py       # Conexión a MySQL con PyMySQL (DictCursor)
├── configuracion.py   # Carga de variables de entorno desde .env / entorno
├── esquema.py         # Modelos y validaciones de entrada con Pydantic
├── index.html         # Interfaz web cliente
├── main.py            # Endpoints, manejadores de error JSON y persistencia
├── request.http       # Colección de pruebas HTTP
├── requirements.txt   # Dependencias del proyecto
├── seguridad.py       # Hash SHA-256, emisión/validación JWT y control de roles
├── servicio_svm.py    # Lógica de entrenamiento y predicción SVC / SVR
└── .env.example       # Plantilla de variables de entorno (teorico no real)
