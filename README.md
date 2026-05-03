# Aplikasi Prediksi Churn Nasabah Kartu Kredit

Aplikasi Streamlit sederhana untuk skripsi:

**Prediksi Churn Nasabah Kartu Kredit Menggunakan CatBoost dengan Optimasi Bayesian dan Interpretasi SHAP**

## Menu Website

1. Beranda
2. Prediksi Churn
3. Evaluasi Model
4. Interpretasi SHAP
5. Tentang

## Cara Menjalankan di Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Cara Deploy ke Streamlit Cloud

1. Upload semua file project ke GitHub.
2. Buka Streamlit Community Cloud.
3. Pilih repository GitHub.
4. Isi main file path dengan `app.py`.
5. Klik Deploy.

## Catatan Upload CSV

Untuk prediksi batch, file CSV harus memiliki kolom fitur berikut:

- Customer_Age
- Gender
- Dependent_count
- Education_Level
- Marital_Status
- Income_Category
- Card_Category
- Months_on_book
- Total_Relationship_Count
- Months_Inactive_12_mon
- Contacts_Count_12_mon
- Credit_Limit
- Total_Revolving_Bal
- Avg_Open_To_Buy
- Total_Amt_Chng_Q4_Q1
- Total_Trans_Amt
- Total_Trans_Ct
- Total_Ct_Chng_Q4_Q1
- Avg_Utilization_Ratio
