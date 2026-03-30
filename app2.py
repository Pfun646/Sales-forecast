# ==============================
# SALES FORECASTING DASHBOARD
# ==============================
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import final_project_presentation as analysis  # your module with train_model & plot_sales_by_month

# ==============================
# CACHE FUNCTIONS
# ==============================
@st.cache_data
def load_prepared_data(rs_file, store_file):
    RS_df = pd.read_csv(rs_file)
    S_df = pd.read_csv(store_file)

    # Merge sales and store metadata
    df = pd.merge(RS_df, S_df, on="Store", how="left")

    # Fill missing competition distance
    if "CompetitionDistance" in df.columns:
        df["CompetitionDistance"].fillna(df["CompetitionDistance"].median(), inplace=True)

    # Convert Date to datetime
    df["Date"] = pd.to_datetime(df["Date"])

    # Extract numeric date features for ML
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df["WeekOfYear"] = df["Date"].dt.isocalendar().week
    df["DayOfWeekNum"] = df["Date"].dt.dayofweek  # 0 = Monday
    df["DayOfWeek"] = df["Date"].dt.day_name()    # For filters and display

    return df

# ==============================
# ✅ FIX: ENCODE STRING COLUMNS TO NUMBERS
# Mirrors the label encoding done in prepare_data_from_dataframes()
# so that no raw string values reach the ML scaler.
# ==============================
def encode_labels(df):
    df = df.copy()

    # StateHoliday: "0"/"a"/"b"/"c" → 0/1/2/3
    if "StateHoliday" in df.columns:
        sh_map = {"0": 0, 0: 0, "a": 1, "b": 2, "c": 3}
        df["StateHoliday"] = df["StateHoliday"].map(sh_map).fillna(0).astype(int)

    # StoreType: "a"/"b"/"c"/"d" → 1/2/3/4  (kept as numbers for ML)
    if "StoreType" in df.columns:
        df["StoreType"] = df["StoreType"].map({"a": 1, "b": 2, "c": 3, "d": 4})

    # Assortment: "a"/"b"/"c" → 0/2/1  (same mapping as original)
    if "Assortment" in df.columns:
        df["Assortment"] = df["Assortment"].map({"a": 0, "b": 2, "c": 1})

    # PromoInterval: string → 0/1/2/3
    if "PromoInterval" in df.columns:
        pi_map = {
            0: 0, "0": 0,
            "Jan,Apr,Jul,Oct": 1,
            "Feb,May,Aug,Nov": 2,
            "Mar,Jun,Sept,Dec": 3
        }
        df["PromoInterval"] = df["PromoInterval"].map(pi_map).fillna(0).astype(int)

    return df

# ==============================
# FUNCTION TO ENCODE CATEGORICALS (one-hot for DayOfWeek etc.)
# ==============================
def encode_features(df, fit_columns=None):
    # DayOfWeek is still a string at this point — one-hot encode it
    cat_cols = ["DayOfWeek"]
    cat_cols = [c for c in cat_cols if c in df.columns]
    df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    # Align columns if encoding test data
    if fit_columns is not None:
        df_encoded = df_encoded.reindex(columns=fit_columns, fill_value=0)

    return df_encoded

# ==============================
# MAIN APP
# ==============================
def main():
    st.set_page_config(page_title="Sales Dashboard", layout="wide")
    st.title("📊 SALES FORECASTING MODEL")

    # --------------------------
    # SIDEBAR - FILE UPLOAD
    # --------------------------
    st.sidebar.header("Upload Data")
    rs_file = st.sidebar.file_uploader("Rossmann Stores Data (CSV)", type=["csv"])
    store_file = st.sidebar.file_uploader("Store Meta Data (CSV)", type=["csv"])
    test_file = st.sidebar.file_uploader("Test Data (CSV, optional)", type=["csv"])

    if rs_file is None or store_file is None:
        st.info("Please upload both CSV files to unlock the dashboard.")
        return

    # --------------------------
    # LOAD DATA
    # --------------------------
    df = load_prepared_data(rs_file, store_file)

    # --------------------------
    # SIDEBAR FILTERS
    # Note: filters use the original string values BEFORE label encoding
    # --------------------------
    st.sidebar.header("Filters")
    store_type = st.sidebar.multiselect("Store Type", options=df['StoreType'].unique(), default=df['StoreType'].unique())
    assortment = st.sidebar.multiselect("Assortment", options=df['Assortment'].unique(), default=df['Assortment'].unique())
    day_of_week = st.sidebar.multiselect("Day of Week", options=df['DayOfWeek'].unique(), default=df['DayOfWeek'].unique())
    state_holiday = st.sidebar.multiselect("State Holiday", options=df['StateHoliday'].unique(), default=df['StateHoliday'].unique())
    school_holiday = st.sidebar.selectbox("School Holiday", options=["All", 0, 1], index=0)
    promo = st.sidebar.selectbox("Promotion", options=["All", "Promo Only", "No Promo"], index=0)

    # Apply filters (on raw string values before encoding)
    df = df[df['StoreType'].isin(store_type)]
    df = df[df['Assortment'].isin(assortment)]
    df = df[df['DayOfWeek'].isin(day_of_week)]
    df = df[df['StateHoliday'].isin(state_holiday)]
    if school_holiday != "All":
        df = df[df['SchoolHoliday'] == school_holiday]
    if promo == "Promo Only":
        df = df[df['Promo'] == 1]
    elif promo == "No Promo":
        df = df[df['Promo'] == 0]

    # --------------------------
    # KPI METRICS
    # --------------------------
    st.header("📊 Key Metrics")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Sales", f"{df['Sales'].sum():,.0f}")
    k2.metric("Average Sales per Store", f"{df.groupby('Store')['Sales'].mean().mean():,.0f}")
    k3.metric("Max Sales", f"{df['Sales'].max():,.0f}")
    k4.metric("Min Sales", f"{df['Sales'].min():,.0f}")

    if df['Promo'].sum() > 0:
        promo_lift = df[df['Promo'] == 1]['Sales'].mean() / df[df['Promo'] == 0]['Sales'].mean()
        st.metric("Promo Lift", f"{promo_lift:.2f}x")

    st.divider()

    # ==========================
    # DATA VISUALIZATION
    # ==========================
    st.header("📈 Data Visualization")

    tab1, tab2 = st.tabs(["Store Insights", "Sales Insights"])

    with tab1:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Store Type vs Assortment")
            store_counts = df.groupby(['StoreType', 'Assortment']).size().unstack().fillna(0)
            fig, ax = plt.subplots(figsize=(8, 6))
            store_counts.plot(kind='bar', stacked=True, ax=ax)
            ax.set_ylabel("Number of Stores")
            ax.set_title("Distribution of Assortment by Store Type")
            st.pyplot(fig)

        with col2:
            st.subheader("Competition Distance Distribution")
            if "CompetitionDistance" in df.columns:
                fig, ax = plt.subplots(figsize=(8, 6))
                sns.histplot(df[df['CompetitionDistance'] < 20000]['CompetitionDistance'], bins=30, kde=False, ax=ax)
                ax.set_xlabel("Distance (meters)")
                ax.set_ylabel("Frequency")
                st.pyplot(fig)

    with tab2:
        col1, col2 = st.columns([2, 1])

        with col1:
            st.subheader("Monthly Sales Trend")
            fig = analysis.plot_sales_by_month(df)
            st.pyplot(fig)

            st.subheader("Sales Distribution by Store Type")
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.boxplot(x='StoreType', y='Sales', data=df, ax=ax)
            st.pyplot(fig)

        with col2:
            st.subheader("Promotion Impact")
            promo_mean = df[df['Promo'] == 1]['Sales'].mean()
            non_promo_mean = df[df['Promo'] == 0]['Sales'].mean()
            st.metric("Avg Promo Lift", f"{promo_mean / non_promo_mean:.2f}x")

            fig, ax = plt.subplots()
            pd.Series([non_promo_mean, promo_mean], index=['No Promo', 'Promo']).plot(kind='bar', ax=ax)
            st.pyplot(fig)

    st.divider()

    # ==========================
    # MODEL TRAINING & FORECAST
    # ==========================
    st.header("🤖 Machine Learning Forecast")
    model_choice = st.selectbox("Select Model", ["RandomForest", "Linear", "Lasso", "Ridge"])

    if 'model_results' not in st.session_state:
        st.session_state.model_results = None

    if st.button("🚀 Train & Predict"):
        with st.spinner(f"Training {model_choice} model..."):

            # ✅ STEP 1: Label-encode string columns (StoreType, Assortment, StateHoliday, etc.)
            df_labeled = encode_labels(df)

            # ✅ STEP 2: One-hot encode DayOfWeek (still a string after label encoding)
            df_encoded = encode_features(df_labeled)

            # ✅ STEP 3: Drop non-feature columns EXCEPT "Sales" and "Open"
            # train_model needs "Sales" (target) and will drop "Open" internally
            cols_to_drop = [col for col in ["Customers", "Date"] if col in df_encoded.columns]
            df_for_model = df_encoded.drop(columns=cols_to_drop, errors="ignore")

            # ✅ STEP 4: Ensure all remaining columns are numeric — drop any leftover strings
            non_numeric = df_for_model.select_dtypes(exclude=["number", "bool"]).columns.tolist()
            if non_numeric:
                st.warning(f"Dropping non-numeric columns before training: {non_numeric}")
                df_for_model = df_for_model.drop(columns=non_numeric, errors="ignore")

            # ✅ STEP 5: Pass full df_for_model to train_model (it extracts X and y internally)
            model, rmse, r2, y_test, y_pred = analysis.train_model(df_for_model, model_choice)

            # Save feature columns for test data alignment
            feature_columns = df_for_model.drop(
                columns=["Sales", "Open"], errors="ignore"
            ).columns

            st.session_state.model_results = {
                "model": model,
                "rmse": rmse,
                "r2": r2,
                "y_test": y_test,
                "y_pred": y_pred,
                "feature_columns": feature_columns
            }

    # ==========================
    # MODEL RESULTS & TEST DATA
    # ==========================
    if st.session_state.model_results:
        res = st.session_state.model_results

        st.subheader("Model Performance on Train/Test Split")
        col1, col2 = st.columns(2)
        col1.metric("RMSE", f"{res['rmse']:.2f}")
        col2.metric("R² Score", f"{res['r2']:.2f}")

        # Plot first 100 samples
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(res['y_test'].values[:100], label="Actual")
        ax.plot(res['y_pred'][:100], linestyle="--", label="Predicted")
        ax.set_title("Train/Test Split: Actual vs Predicted")
        ax.set_xlabel("Samples")
        ax.set_ylabel("Sales")
        ax.legend()
        st.pyplot(fig)

        # Show table & download
        results_df = pd.DataFrame({"Actual": res['y_test'].values, "Predicted": res['y_pred']})
        st.dataframe(results_df.head(50))
        csv = results_df.to_csv(index=False).encode('utf-8')
        st.download_button("📥 Download Predictions", data=csv, file_name="predictions.csv", mime="text/csv")

        # --------------------------
        # TEST DATA COMPARISON
        # --------------------------
        if test_file:
            st.subheader("Test Dataset Comparison")
            test_df = pd.read_csv(test_file)
            test_df["Date"] = pd.to_datetime(test_df["Date"])
            test_df["Year"] = test_df["Date"].dt.year
            test_df["Month"] = test_df["Date"].dt.month
            test_df["Day"] = test_df["Date"].dt.day
            test_df["WeekOfYear"] = test_df["Date"].dt.isocalendar().week
            test_df["DayOfWeekNum"] = test_df["Date"].dt.dayofweek
            test_df["DayOfWeek"] = test_df["Date"].dt.day_name()

            # ✅ Apply same label + one-hot encoding pipeline to test data
            test_labeled = encode_labels(test_df)
            test_encoded = encode_features(test_labeled, fit_columns=res['feature_columns'])

            # Predict
            y_test_pred = res['model'].predict(test_encoded)

            comp_df = pd.DataFrame({
                "Store": test_df['Store'],
                "Predicted Sales": y_test_pred
            })

            # Include actual sales if present in test file
            if "Sales" in test_df.columns:
                comp_df["Actual Sales"] = test_df['Sales'].values

                fig, ax = plt.subplots(figsize=(12, 4))
                ax.plot(test_df['Sales'].values[:100], label="Actual")
                ax.plot(y_test_pred[:100], linestyle="--", label="Predicted")
                ax.set_title("Test Data: Actual vs Predicted")
                ax.set_xlabel("Samples")
                ax.set_ylabel("Sales")
                ax.legend()
                st.pyplot(fig)

            st.dataframe(comp_df.head(50))
            csv_test = comp_df.to_csv(index=False).encode('utf-8')
            st.download_button("📥 Download Test Predictions", data=csv_test, file_name="test_predictions.csv", mime="text/csv")

if __name__ == "__main__":
    main()