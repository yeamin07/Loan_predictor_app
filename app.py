import gradio as gr
import numpy as np
import pandas as pd 
import pickle 


# 1. Load the model 
with open('loan_predict_xgboost.pkl','rb') as file:
    model = pickle.load(file) 


# the logic function
def predict_loan_status(
    Gender,	Married,Dependents,	Education,Self_Employed,ApplicantIncome,CoapplicantIncome,LoanAmount,Loan_Amount_Term,Credit_History,Property_Area
                       ):
    
    
    input_df = pd.DataFrame([[
        Gender,	Married,Dependents,	Education,Self_Employed,ApplicantIncome,        CoapplicantIncome,LoanAmount,Loan_Amount_Term,Credit_History,Property_Area
    ]],
    columns = ['Gender','Married','Dependents','Education','Self_Employed','ApplicantIncome',      'CoapplicantIncome','LoanAmount','Loan_Amount_Term','Credit_History','Property_Area'])

    # predict
    prediction = model.predict(input_df)[0]

    return f'No-{prediction}.Not getting loan.' if prediction == 0 else f'Yes-{prediction}.Getting loan.'


# 3. The App Interface
# Defining inputs in a list to keep it clean
inputs = [
    gr.Radio(['Male','Female'],label='Gender'),
    gr.Radio(['No','Yes'],label='Married'),
    gr.Radio(['0','1','2','3'], label='Dependents'),
    gr.Radio(['Not Graduate','Graduate'],label='Education'),
    gr.Radio(['No','Yes'],label='Self_Employed'),
    gr.Number(label="ApplicantIncome"),
    gr.Number(label="CoapplicantIncome"),
    gr.Number(label="LoanAmount"),
    gr.Number(label="Loan_Amount_Term"),
    gr.Radio(['1','0'], label='Credit_History', value='1'),
    gr.Radio(['Urban','Rural','Semiurban'],label='Property_Area')
]


app = gr.Interface(
    fn=predict_loan_status,
    inputs=inputs, 
    outputs='text',
    title='Loan Predictor'
)

app.launch(share=True)