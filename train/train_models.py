from data.dataset_loader import load_data
from models import cnn_model_a, cnn_model_b

x_train, y_train, x_test, y_test = load_data()

model_a = cnn_model_a.build_model()
model_b = cnn_model_b.build_model()

print("Training Model A...")
model_a.fit(x_train, y_train, epochs=10, batch_size=32)
model_a.save("model_a.h5")

print("Training Model B...")
model_b.fit(x_train, y_train, epochs=10, batch_size=32)
model_b.save("model_b.h5")
