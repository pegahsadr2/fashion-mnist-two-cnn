from tensorflow.keras.models import load_model
from data.dataset_loader import load_data
from ensemble.ensemble import average_ensemble
import numpy as np

x_train, y_train, x_test, y_test = load_data()

model_a = load_model("model_a.h5")
model_b = load_model("model_b.h5")

pred_a = model_a.predict(x_test)
pred_b = model_b.predict(x_test)

final_pred = average_ensemble(pred_a, pred_b)
y_pred = np.argmax(final_pred, axis=1)

accuracy = (y_pred == y_test).mean()
print("Ensemble Accuracy:", accuracy)
