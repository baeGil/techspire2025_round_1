import pandas as pd
import os

def feature_engineering(input_file, output_dir=None):
    """
    Process churn data by applying feature engineering and transformations.
    """
    # Read the input data
    df = pd.read_csv(input_file)
    
    # 1. Drop unnecessary columns
    columns_to_drop = ['days_since_last_order', 'orders_2024', 'gmv_2024', 'user_id', 'city']
    df.drop(columns=columns_to_drop, errors='ignore', inplace=True)
    
    # 2. Create domain-specific features
    # Inactivity ratio
    df['inactivity_ratio'] = df['rfm_recency'] / df['reg_days']
    
    # Refund order ratio
    df['refund_order_ratio'] = df['refunds_count_2024'] / (df['rfm_frequency'] + 1)
    
    # Session decay rate
    df['session_decay_rate'] = (df['sessions_30d'] / 30) - (df['sessions_90d'] / 90)
    
    # Conversion rates
    df['session_conversion_30d'] = df['orders_30d'] / (df['sessions_30d'] + 1)
    df['session_conversion_90d'] = df['orders_90d'] / (df['sessions_90d'] + 1)
    df['search_query_conversion_30d'] = df['orders_30d'] / (df['search_queries_30d'] + 1)
    
    data_eng = df.copy()
    
    # Save files if output directory is provided
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        data_eng_path = os.path.join(output_dir, 'data_eng.csv')
        
        data_eng.to_csv(data_eng_path, index=False)
        print(f"Saved processed data to {data_eng_path}")
    
    return data_eng