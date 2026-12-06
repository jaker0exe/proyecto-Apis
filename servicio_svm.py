import numpy as np
from fastapi import HTTPException, status
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.metrics import accuracy_score, r2_score, mean_squared_error


def _validar_array_finito(arr: np.ndarray, nombre_campo: str):
    if not np.all(np.isfinite(arr)):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "estado": "error",
                "mensaje": "Los datos enviados son incorrectos",
                "errores": [
                    {
                        "campo": nombre_campo,
                        "detalle": "Se detectaron valores NaN o infinitos no permitidos"
                    }
                ]
            }
        )


def ejecutar_clasificacion_svm(payload) -> dict:
    X_train = np.array(payload.X_train, dtype=float)
    y_train = np.array(payload.y_train)
    X_predict = np.array(payload.X_predict, dtype=float)

    _validar_array_finito(X_train, "X_train")
    _validar_array_finito(X_predict, "X_predict")

    try:
        modelo_base = SVC(
            kernel=payload.kernel,
            C=payload.C,
            gamma=payload.gamma
        )
        pipeline = make_pipeline(StandardScaler(), modelo_base) if payload.escalar_datos else modelo_base
        pipeline.fit(X_train, y_train)

        predicciones = pipeline.predict(X_predict).tolist()
        y_train_pred = pipeline.predict(X_train)
        exactitud_entrenamiento = float(accuracy_score(y_train, y_train_pred))

        estimador = pipeline.named_steps["svc"] if payload.escalar_datos else pipeline
        vectores_soporte_por_clase = estimador.n_support_.tolist()
        total_vectores_soporte = int(sum(vectores_soporte_por_clase))

        return {
            "algoritmo": "SVC",
            "kernel": payload.kernel,
            "C": payload.C,
            "gamma": payload.gamma,
            "escalado": payload.escalar_datos,
            "exactitud_entrenamiento": round(exactitud_entrenamiento, 4),
            "clases": estimador.classes_.tolist(),
            "total_vectores_soporte": total_vectores_soporte,
            "vectores_soporte_por_clase": vectores_soporte_por_clase,
            "predicciones": predicciones
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "estado": "error",
                "mensaje": "Error durante el procesamiento estadístico SVM",
                "errores": [{"campo": "modelo_svm", "detalle": str(exc)}]
            }
        )


def ejecutar_prediccion_svr(payload) -> dict:
    X_train = np.array(payload.X_train, dtype=float)
    y_train = np.array(payload.y_train, dtype=float)
    X_predict = np.array(payload.X_predict, dtype=float)

    _validar_array_finito(X_train, "X_train")
    _validar_array_finito(y_train, "y_train")
    _validar_array_finito(X_predict, "X_predict")

    try:
        modelo_base = SVR(
            kernel=payload.kernel,
            C=payload.C,
            epsilon=payload.epsilon
        )
        pipeline = make_pipeline(StandardScaler(), modelo_base) if payload.escalar_datos else modelo_base
        pipeline.fit(X_train, y_train)

        predicciones = [round(float(val), 4) for val in pipeline.predict(X_predict)]
        y_train_pred = pipeline.predict(X_train)

        r2 = float(r2_score(y_train, y_train_pred))
        mse = float(mean_squared_error(y_train, y_train_pred))
        estimador = pipeline.named_steps["svr"] if payload.escalar_datos else pipeline

        return {
            "algoritmo": "SVR",
            "kernel": payload.kernel,
            "C": payload.C,
            "epsilon": payload.epsilon,
            "escalado": payload.escalar_datos,
            "r2_entrenamiento": round(r2, 4),
            "mse_entrenamiento": round(mse, 4),
            "total_vectores_soporte": int(len(estimador.support_)),
            "predicciones": predicciones
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "estado": "error",
                "mensaje": "Error durante el procesamiento estadístico SVR",
                "errores": [{"campo": "modelo_svm", "detalle": str(exc)}]
            }
        )