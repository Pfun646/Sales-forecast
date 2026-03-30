import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

def prepare_data_from_dataframes(RS_df: pd.DataFrame, S_df: pd.DataFrame) -> pd.DataFrame:
    # Preprocessing logic
    S_df["CompetitionDistance"].fillna(S_df["CompetitionDistance"].median(), inplace=True)
    S_df["CompetitionOpenSinceMonth"] = S_df["CompetitionOpenSinceMonth"].fillna(0)
    S_df["CompetitionOpenSinceYear"] = S_df["CompetitionOpenSinceYear"].fillna(0)
    S_df["Promo2SinceWeek"] = S_df["Promo2SinceWeek"].fillna(0)
    S_df["Promo2SinceYear"] = S_df["Promo2SinceYear"].fillna(0)
    S_df["PromoInterval"] = S_df["PromoInterval"].fillna(0)
    S_df.loc[S_df["PromoInterval"] == "Jan,Apr,Jul,Oct", "PromoInterval"] = 1
    S_df.loc[S_df["PromoInterval"] == "Feb,May,Aug,Nov", "PromoInterval"] = 2
    S_df.loc[S_df["PromoInterval"] == "Mar,Jun,Sept,Dec", "PromoInterval"] = 3
    S_df["PromoInterval"] = S_df["PromoInterval"].astype(int, copy=False)

    RS_df.loc[RS_df["StateHoliday"] == "0", "StateHoliday"] = 0
    RS_df.loc[RS_df["StateHoliday"] == "a", "StateHoliday"] = 1
    RS_df.loc[RS_df["StateHoliday"] == "b", "StateHoliday"] = 2
    RS_df.loc[RS_df["StateHoliday"] == "c", "StateHoliday"] = 3
    RS_df["StateHoliday"] = RS_df["StateHoliday"].astype(int, copy=False)

    df = pd.merge(RS_df, S_df, on="Store", how="left")
    df["StoreType"] = df["StoreType"].map({"a": 1, "b": 2, "c": 3, "d": 4})
    df["Assortment"] = df["Assortment"].map({"a": 0, "c": 1, "b": 2})

    df["Date"] = pd.to_datetime(df["Date"])
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df.drop("Date", axis=1, inplace=True)

    return df

def plot_sales_by_month(df):
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=df, x="Month", y="Sales", ax=ax)
    plt.title("Sales by Month")
    return fig

def train_model(df, model_name="RandomForest"):
    # ✅ FIX: errors="ignore" prevents KeyError if "Sales" or "Open"
    # are already dropped before this function is called
    X = df.drop(columns=["Sales", "Open"], errors="ignore")
    y = df["Sales"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    if model_name == "Linear":
        model = LinearRegression()
    elif model_name == "Lasso":
        model = Lasso(alpha=0.0001, max_iter=3000)
    elif model_name == "Ridge":
        model = Ridge(alpha=0.01)
    elif model_name == "RandomForest":
        model = RandomForestRegressor(n_estimators=80, min_samples_split=2, min_samples_leaf=1, max_depth=None, n_jobs=-1)
    else:
        raise ValueError("Unsupported model. Choose from 'Linear', 'Lasso', 'Ridge', 'RandomForest'.")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    return model, rmse, r2, y_test, y_pred

# NEW: Finance Analysis Functions
def finance_analysis(df):
    """
    Comprehensive finance analysis:
    1. Total revenue and total sales per store
    2. Sales per region
    """
    # Filter only open stores (assuming Open=1 means store was open)
    df_open = df[df['Open'] == 1].copy()

    # 1. Total Revenue and Total Sales per Store
    store_financials = df_open.groupby('Store').agg({
        'Sales': ['sum', 'count'],
        'Customers': 'sum'
    }).round(2)

    # Rename columns for clarity
    store_financials.columns = ['Total_Sales', 'Days_Open', 'Total_Customers']
    store_financials['Avg_Sales_Per_Day'] = (store_financials['Total_Sales'] / store_financials['Days_Open']).round(2)
    store_financials['Avg_Customers_Per_Day'] = (store_financials['Total_Customers'] / store_financials['Days_Open']).round(2)

    # 2. Sales per Region (using StoreType as proxy for region)
    region_sales = df_open.groupby('StoreType').agg({
        'Sales': ['sum', 'mean', 'count'],
        'Customers': 'sum'
    }).round(2)
    region_sales.columns = ['Total_Region_Sales', 'Avg_Region_Sales', 'Days_Open', 'Total_Region_Customers']

    return store_financials, region_sales

def plot_financial_analysis(store_financials, region_sales):
    """Create visualizations for financial analysis"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # Top stores by total sales
    top_stores = store_financials.nlargest(10, 'Total_Sales')
    axes[0,0].bar(range(len(top_stores)), top_stores['Total_Sales'])
    axes[0,0].set_title('Top 10 Stores by Total Sales')
    axes[0,0].set_xlabel('Store')
    axes[0,0].set_ylabel('Total Sales')

    # Average sales per day distribution
    axes[0,1].hist(store_financials['Avg_Sales_Per_Day'], bins=30, edgecolor='black')
    axes[0,1].set_title('Distribution of Avg Sales Per Day')
    axes[0,1].set_xlabel('Avg Sales Per Day')

    # Region sales comparison
    region_sales['Total_Region_Sales'].plot(kind='bar', ax=axes[1,0])
    axes[1,0].set_title('Total Sales by Store Type/Region')
    axes[1,0].set_xlabel('Store Type')
    axes[1,0].set_ylabel('Total Sales')

    # Sales vs Customers correlation
    axes[1,1].scatter(store_financials['Total_Sales'], store_financials['Total_Customers'], alpha=0.6)
    axes[1,1].set_title('Total Sales vs Total Customers')
    axes[1,1].set_xlabel('Total Sales')
    axes[1,1].set_ylabel('Total Customers')

    plt.tight_layout()
    return fig