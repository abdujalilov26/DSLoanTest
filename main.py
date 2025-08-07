from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import uvicorn

model = joblib.load('model (6).pkl')
scaler = joblib.load('scaler (2).pkl')


loan_app = FastAPI()


class LoanSchema(BaseModel):
    loan_id: float
    no_of_dependents: float
    education: str
    self_employed: str
    income_annum: float
    loan_amount: float
    loan_term: float
    cibil_score: float
    residential_assets_value: int
    commercial_assets_value: int
    luxury_assets_value:  int
    bank_asset_value: float


@loan_app.post('/predict/')
async def predict(loan: LoanSchema):
    data = loan.dict()


    education_date = data.pop('education')
    self_employed_date = data.pop('self_employed')

    education = [1 if education_date == 'Not Graduate' else 0]
    self_employed_value = [1 if self_employed_date == 'Yes' else 0]

    features = list(data.values()) + education + self_employed_value
    scaled_data = scaler.transform([features])
    prod = model.predict(scaled_data)[0]
    return {"approved": prod}





if __name__ == '__main__':
    uvicorn.run(loan_app, host='127.0.0.1', port=8080)