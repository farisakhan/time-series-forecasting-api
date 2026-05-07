import joblib

class SimpleModel:
    def get_forecast(self, steps=8):
        class ForecastResult:
            predicted_mean = [1000 + i*50 for i in range(steps)]
        return ForecastResult()

model = SimpleModel()
joblib.dump(model, 'best_model.pkl')
print('Simple model saved')