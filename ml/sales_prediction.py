import os
import sys
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from datetime import datetime
from dateutil.relativedelta import relativedelta
import numpy as np
import warnings
warnings.filterwarnings('ignore')

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from storage.db_operations import fetch_data

def sales_prediction():
    # Get target month input
    target_input = input("📅 Enter target month & year for prediction (MM-YYYY): ").strip()
    try:
        target_date = datetime.strptime(target_input, "%m-%Y")
    except ValueError:
        print("❌ Invalid format! Please use MM-YYYY (e.g., 01-2026).")
        return

    # Fetch data from MongoDB
    print("📥 Loading data from MongoDB...")
    data = fetch_data('processed_ecommerce_data')
    if not data:
        print("❌ No data found in MongoDB.")
        return

    df = pd.DataFrame(data)
    
    # Convert and process dates
    df['OrderDate'] = pd.to_datetime(df['OrderDate'], format="%d-%m-%Y", errors='coerce')
    df = df.dropna(subset=['OrderDate'])
    
    # Create time-based features
    df['Month'] = df['OrderDate'].dt.month
    df['Year'] = df['OrderDate'].dt.year
    df['Quarter'] = df['OrderDate'].dt.quarter
    
    # Analyze yearly growth rates
    print("\n📈 YEARLY GROWTH ANALYSIS")
    print("=" * 50)
    
    # Calculate yearly revenue and quantity
    yearly_data = df.groupby('Year').agg({
        'Quantity': 'sum',
        'Price': 'mean',
        'OrderID': 'count'
    }).rename(columns={'OrderID': 'TransactionCount'})
    
    yearly_data['Revenue'] = yearly_data['Quantity'] * yearly_data['Price']
    
    # Calculate growth rates
    yearly_data['Quantity_Growth'] = yearly_data['Quantity'].pct_change() * 100
    yearly_data['Revenue_Growth'] = yearly_data['Revenue'].pct_change() * 100
    yearly_data['Transaction_Growth'] = yearly_data['TransactionCount'].pct_change() * 100
    
    print(yearly_data.round(2))
    print("=" * 50)
    
    # Calculate average growth rates
    avg_quantity_growth = yearly_data['Quantity_Growth'].mean()
    avg_revenue_growth = yearly_data['Revenue_Growth'].mean()
    avg_transaction_growth = yearly_data['Transaction_Growth'].mean()
    
    print(f"📊 Average Annual Growth Rates:")
    print(f"→ Quantity: {avg_quantity_growth:.1f}%")
    print(f"→ Revenue: {avg_revenue_growth:.1f}%")
    print(f"→ Transactions: {avg_transaction_growth:.1f}%")
    print("=" * 50)
    
    # Use all available historical data
    start_date = df['OrderDate'].min()
    print(f"📅 Using data from: {start_date.strftime('%b %Y')} to {df['OrderDate'].max().strftime('%b %Y')}")
    
    # Enhanced feature engineering with growth-based features
    df['Revenue'] = df['Price'] * df['Quantity']
    
    # Create monthly aggregated data
    monthly_data = df.groupby(['Category', 'Year', 'Month']).agg({
        'Quantity': 'sum',
        'Revenue': 'sum',
        'OrderID': 'count'
    }).rename(columns={'OrderID': 'Transactions'}).reset_index()
    
    # Calculate monthly growth rates for each category
    monthly_data = monthly_data.sort_values(['Category', 'Year', 'Month'])
    monthly_data['Monthly_Growth'] = monthly_data.groupby('Category')['Quantity'].pct_change() * 100
    monthly_data['Yearly_Growth'] = monthly_data.groupby('Category')['Quantity'].pct_change(12) * 100
    
    # Remove rows with missing growth data
    monthly_data = monthly_data.dropna()
    
    if monthly_data.empty:
        print("❌ Not enough data for growth analysis.")
        return
    
    # Prepare features for prediction
    features = pd.get_dummies(monthly_data[['Category', 'Year', 'Month', 
                                          'Monthly_Growth', 'Yearly_Growth']], 
                            columns=['Category'])
    
    target = monthly_data['Quantity']
    
    # Scale numerical features
    scaler = StandardScaler()
    numerical_features = ['Year', 'Month', 'Monthly_Growth', 'Yearly_Growth']
    features[numerical_features] = scaler.fit_transform(features[numerical_features])
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )
    
    # Use Gradient Boosting with growth-focused parameters
    model = GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.1,
        max_depth=4,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    
    # Model evaluation
    y_pred = model.predict(X_test)
    
    print("\n✅ Model Evaluation:")
    print(f"→ MSE: {mean_squared_error(y_test, y_pred):.2f}")
    print(f"→ MAE: {mean_absolute_error(y_test, y_pred):.2f}")
    print(f"→ R² Score: {r2_score(y_test, y_pred):.3f}")
    
    # Prepare prediction for target month
    print(f"\n🎯 PREDICTIONS FOR {target_input} BASED ON GROWTH TRENDS")
    print("=" * 60)
    
    # Get latest data for each category
    latest_data = monthly_data.sort_values(['Category', 'Year', 'Month']).groupby('Category').tail(1)
    
    category_predictions = {}
    growth_based_predictions = {}
    
    for _, category_data in latest_data.iterrows():
        category = category_data['Category']
        
        # Method 1: Machine Learning prediction
        pred_input = pd.DataFrame(0, index=[0], columns=features.columns)
        
        pred_input['Year'] = target_date.year
        pred_input['Month'] = target_date.month
        pred_input['Monthly_Growth'] = category_data['Monthly_Growth']
        pred_input['Yearly_Growth'] = category_data['Yearly_Growth']
        
        # Set category
        category_col = f"Category_{category}"
        if category_col in pred_input.columns:
            pred_input[category_col] = 1
        
        # Scale features
        pred_input[numerical_features] = scaler.transform(pred_input[numerical_features])
        
        ml_prediction = max(0, int(round(model.predict(pred_input)[0])))
        
        # Method 2: Growth rate based prediction (simple extrapolation)
        latest_quantity = category_data['Quantity']
        growth_rate = avg_quantity_growth / 12  # Monthly growth rate
        
        growth_prediction = max(0, int(round(latest_quantity * (1 + growth_rate/100))))
        
        # Use weighted average (70% ML, 30% growth-based)
        final_prediction = int(round(0.7 * ml_prediction + 0.3 * growth_prediction))
        
        # Calculate revenue (use average price from historical data)
        category_sales = df[df['Category'] == category]
        avg_price = category_sales['Price'].mean() if not category_sales.empty else 0
        revenue = final_prediction * avg_price
        
        category_predictions[category] = {
            'quantity': final_prediction,
            'revenue': revenue,
            'growth_rate': f"{growth_rate:.1f}%",
            'ml_prediction': ml_prediction,
            'growth_prediction': growth_prediction
        }
        
        growth_based_predictions[category] = growth_prediction
    
    # Print detailed predictions
    total_ml = 0
    total_growth = 0
    total_final = 0
    total_revenue = 0
    
    print(f"\n{'Category':<15} {'ML Pred':<8} {'Growth Pred':<12} {'Final Pred':<10} {'Revenue':<12} {'Growth Rate':<12}")
    print("-" * 70)
    
    for category, pred in category_predictions.items():
        total_ml += pred['ml_prediction']
        total_growth += pred['growth_prediction']
        total_final += pred['quantity']
        total_revenue += pred['revenue']
        
        print(f"{category:<15} {pred['ml_prediction']:<8} {pred['growth_prediction']:<12} {pred['quantity']:<10} "
              f"₹{pred['revenue']:<10.2f} {pred['growth_rate']:<12}")
    
    print("-" * 70)
    print(f"{'TOTAL':<15} {total_ml:<8} {total_growth:<12} {total_final:<10} ₹{total_revenue:<10.2f}")
    print("=" * 70)
    
    # Growth trend analysis
    print(f"\n📈 PREDICTION SUMMARY FOR {target_input}:")
    print(f"→ Total Predicted Quantity: {total_final} units")
    print(f"→ Total Predicted Revenue: ₹{total_revenue:,.2f}")
    print(f"→ Based on average growth rate: {avg_quantity_growth:.1f}% annually")
    print(f"→ Equivalent monthly growth: {avg_quantity_growth/12:.1f}%")
    
    # Confidence assessment
    if len(yearly_data) >= 3:
        print("✅ High confidence: Multiple years of growth data available")
    elif len(yearly_data) == 2:
        print("📊 Medium confidence: Limited yearly data, using trends cautiously")
    else:
        print("⚠️  Low confidence: Insufficient yearly data for reliable growth analysis")

if __name__ == "__main__":
    sales_prediction()