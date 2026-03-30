import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import final_project_presentation as analysis

def main():
    st.set_page_config(page_title="Rossmann BI Dashboard", layout="wide")
    st.title("📊 Rossmann Store Sales Intelligence")

    # --- 1. DATA UPLOAD ---
    st.sidebar.header("Upload Data")
    rs_file = st.sidebar.file_uploader("Rossmann Stores Data (CSV)", type=["csv"])
    store_file = st.sidebar.file_uploader("Store Metadata (CSV)", type=["csv"])

    if rs_file is None or store_file is None:
        st.info("Please upload both CSV files to unlock the dashboard.")
        return

    # Load Data using cache to prevent reloading on every interaction
    @st.cache_data 
    def load_prepared_data(rs, s):
        RS_df = pd.read_csv(rs)
        S_df = pd.read_csv(s)
        return analysis.prepare_data_from_dataframes(RS_df, S_df)

    df = load_prepared_data(rs_file, store_file)

    # --- 2. BI INSIGHTS SECTION ---
    st.header("📈 Business Intelligence Insights")
    
    # Tabs for organized viewing
    tab1, tab2 = st.tabs(["Store Characteristics", "Sales Performance"])

    with tab1:
        col_char1, col_char2 = st.columns(2)
        
        with col_char1:
            st.subheader("Store Type vs. Assortment")
            # Create a cross-tabulation of StoreType and Assortment
            store_counts = df.groupby(['StoreType', 'Assortment']).size().unstack().fillna(0)
            
            fig_store, ax_store = plt.subplots(figsize=(8, 6))
            store_counts.plot(kind='bar', stacked=True, ax=ax_store, color=['#4e79a7', '#f28e2b', '#e15759'])
            ax_store.set_ylabel("Number of Stores")
            ax_store.set_title("Distribution of Assortment by Store Type")
            st.pyplot(fig_store)
            st.caption("Insight: Store Type 'b' is often the only one with 'Extra' assortments.")

        with col_char2:
            st.subheader("Competition Distance Distribution")
            fig_dist, ax_dist = plt.subplots(figsize=(8, 6))
            # Filtering out outliers (dist < 20km) for better visualization
            df[df['CompetitionDistance'] < 20000]['CompetitionDistance'].hist(bins=30, ax=ax_dist, color='skyblue', edgecolor='black')
            ax_dist.set_xlabel("Distance (meters)")
            ax_dist.set_ylabel("Frequency")
            st.pyplot(fig_dist)

    with tab2:
        col_perf1, col_perf2 = st.columns([2, 1])
        
        with col_perf1:
            st.subheader("Monthly Sales Trend")
            fig1 = analysis.plot_sales_by_month(df)
            st.pyplot(fig1)
        
        with col_perf2:
            st.subheader("Promotion Impact")
            # Calculate Promo Lift
            promo_mean = df[df['Promo'] == 1]['Sales'].mean()
            non_promo_mean = df[df['Promo'] == 0]['Sales'].mean()
            promo_lift = promo_mean / non_promo_mean
            
            st.metric("Avg. Promo Lift", f"{promo_lift:.2f}x", delta=f"{(promo_lift-1)*100:.1f}%")
            
            fig_promo, ax_promo = plt.subplots()
            pd.Series([non_promo_mean, promo_mean], index=['No Promo', 'Promo']).plot(kind='bar', ax=ax_promo, color=['#ff9999','#66b3ff'])
            st.pyplot(fig_promo)

    st.divider()

    # --- 3. MODEL TRAINING SECTION ---
    st.header("🤖 Machine Learning Forecast")
    
    model_choice = st.selectbox("Select Prediction Model", ["RandomForest", "Linear", "Lasso", "Ridge"])
    
    # Initialize session state for model results so they don't disappear
    if 'model_results' not in st.session_state:
        st.session_state.model_results = None

    if st.button("🚀 Train & Predict"):
        with st.spinner(f"Training {model_choice} model... this may take a moment."):
            # Using your existing analysis function
            model, rmse, r2, y_test, y_pred = analysis.train_model(df, model_choice)
            
            # Save to session state so it persists
            st.session_state.model_results = {
                "rmse": rmse, 
                "r2": r2, 
                "y_test": y_test, 
                "y_pred": y_pred
            }

    # --- 4. RESULTS DISPLAY ---
    if st.session_state.model_results:
        res = st.session_state.model_results
        
        m_col1, m_col2 = st.columns(2)
        m_col1.metric("RMSE (Error)", f"{res['rmse']:.2f}")
        m_col2.metric("R² Score (Accuracy)", f"{res['r2']:.2f}")

        st.subheader("Actual vs. Predicted Sales (Test Sample)")
        fig_res, ax_res = plt.subplots(figsize=(12, 4))
        
        # Showing a sample of 100 points for readability
        ax_res.plot(res['y_test'].values[:100], label="Actual", alpha=0.7, color='black') 
        ax_res.plot(res['y_pred'][:100], label="Predicted", alpha=0.7, linestyle='--', color='orange')
        
        # --- ADDED LABELS HERE ---
        ax_res.set_xlabel("Time (Test Data Index / Samples)")
        ax_res.set_ylabel("Sales (Euros)")
        ax_res.set_title("Model Prediction Performance (First 100 Samples)")
        # -------------------------

        ax_res.legend()
        st.pyplot(fig_res)
        with st.expander("View Raw Prediction Table"):
            results_df = pd.DataFrame({"Actual": res['y_test'].values, "Predicted": res['y_pred']})
            st.dataframe(results_df.head(50))
            
            # Add Download Button
            csv = results_df.to_csv(index=False).encode('utf-8')
            st.download_button("📥 Download Predictions", data=csv, file_name="predictions.csv", mime="text/csv")

if __name__ == "__main__":
    main()