from flask import Flask, jsonify, request
from flask_cors import CORS
import requests
import pandas as pd
import json
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
from datetime import datetime, timedelta
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# API Configuration
BASE_URL = "http://localhost/batospring/admin"
API_KEY = "755a292d669e00fa9543ecd0e6357c75"
CSRF_TOKEN = "cc116e959943840329e699afbd8553af"

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "X-CSRF-Token": CSRF_TOKEN,
    "Content-Type": "application/json"
}

# Global variables to store processed data
processed_data = {}
data_initialized = False

def get_bookings():
    """Kunin lahat ng booking records"""
    try:
        response = requests.get(f"{BASE_URL}/bookings", headers=headers, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"Error fetching bookings: {e}")
        return {"data": []}

def get_resources():
    """Kunin lahat ng resources"""
    try:
        response = requests.get(f"{BASE_URL}/resources", headers=headers, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"Error fetching resources: {e}")
        return {"data": []}

def get_users():
    """Kunin lahat ng users"""
    try:
        response = requests.get(f"{BASE_URL}/accounts", headers=headers, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"Error fetching users: {e}")
        return {"data": []}

def safe_numeric(value, default=0):
    """Safely convert value to numeric"""
    try:
        return float(value)
    except (ValueError, TypeError):
        return default

def create_prediction_features(df, resources_df):
    """Create features for prediction models"""
    features = df.copy()
    features['guests'] = pd.to_numeric(features['guests'], errors='coerce')
    features['amount'] = pd.to_numeric(features['amount'], errors='coerce')

    features['dayofweek'] = features['check_in'].dt.dayofweek
    features['month'] = features['check_in'].dt.month
    features['is_weekend'] = features['dayofweek'].isin([5, 6]).astype(int)
    features['is_holiday_season'] = features['month'].isin([12, 1, 4, 5]).astype(int)

    # Safe resource merge
    resource_features = resources_df.copy()
    for col in ['resource_name', 'capacity', 'day_rate', 'night_rate']:
        if col not in resource_features.columns:
            resource_features[col] = np.nan

    features = features.merge(resource_features[['resource_name', 'capacity', 'day_rate', 'night_rate']], 
                              on='resource_name', how='left')

    features['is_day_rate'] = (features['rate'] == 'day').astype(int)
    
    # Safe monthly average calculation
    monthly_avg = features.groupby('month')['guests'].transform('mean')
    features['monthly_avg'] = monthly_avg.fillna(features['guests'].mean())

    return features

def predict_tomorrow_guests(resource_name, bookings_df, resources_df, min_bookings=2):
    """Predict tomorrow's guests for a specific resource"""
    
    # Filter data for this resource
    resource_data = bookings_df[bookings_df['resource_name'] == resource_name].copy()
    
    # Get tomorrow's date
    tomorrow = datetime.now() + timedelta(days=1)
    tomorrow_dayofweek = tomorrow.weekday()
    tomorrow_month = tomorrow.month
    tomorrow_is_weekend = 1 if tomorrow_dayofweek in [5, 6] else 0
    tomorrow_is_holiday_season = 1 if tomorrow_month in [12, 1, 4, 5] else 0

    # Check if we have sufficient data
    if len(resource_data) < min_bookings:
        # Even with insufficient data, we can provide a basic estimate
        if len(resource_data) > 0:
            avg_guests = resource_data['guests'].mean()
            resource_info = resources_df[resources_df['resource_name'] == resource_name]
            if len(resource_info) > 0:
                capacity = safe_numeric(resource_info['capacity'].iloc[0], 4)
            else:
                capacity = max(4, avg_guests * 1.5)
            prediction = max(1, min(capacity, round(avg_guests)))
            return "Estimated (low data)", len(resource_data), prediction
        else:
            # No data at all - use default prediction
            resource_info = resources_df[resources_df['resource_name'] == resource_name]
            if len(resource_info) > 0:
                capacity = safe_numeric(resource_info['capacity'].iloc[0], 4)
                default_prediction = round(capacity * 0.5) if tomorrow_is_weekend else round(capacity * 0.3)
                return "Default estimate", 0, max(1, default_prediction)
            else:
                return "Insufficient data", 0, None
    
    # Get resource capacity and rates
    resource_info = resources_df[resources_df['resource_name'] == resource_name]
    if len(resource_info) > 0:
        capacity = safe_numeric(resource_info['capacity'].iloc[0], 4)
    else:
        capacity = safe_numeric(resource_data['guests'].max() if len(resource_data) > 0 else 4, 4)
    
    # Prepare training data
    X_train = []
    y_train = []
    
    for _, booking in resource_data.iterrows():
        if all(col in booking for col in ['check_in_dayofweek', 'check_in_month', 'is_weekend', 'is_holiday_season', 'guests']):
            guests = safe_numeric(booking['guests'], 1)
            features = [
                safe_numeric(booking['check_in_dayofweek'], 0),
                safe_numeric(booking['check_in_month'], 1),
                safe_numeric(booking['is_weekend'], 0),
                safe_numeric(booking['is_holiday_season'], 0),
                capacity
            ]
            X_train.append(features)
            y_train.append(guests)
    
    if len(X_train) < min_bookings:
        avg_guests = resource_data['guests'].mean()
        prediction = max(1, min(capacity, round(avg_guests)))
        return "Average-based (low data)", len(X_train), prediction
    
    if len(set(y_train)) < 2:
        avg_guests = resource_data['guests'].mean()
        prediction = max(1, min(capacity, round(avg_guests)))
        return "Average-based (low variety)", len(resource_data), prediction
    
    # Prepare tomorrow's features
    tomorrow_features = [
        tomorrow_dayofweek,
        tomorrow_month,
        tomorrow_is_weekend,
        tomorrow_is_holiday_season,
        capacity
    ]
    
    try:
        from sklearn.linear_model import LinearRegression
        
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        
        if len(X_train) < 10:
            model = LinearRegression()
        else:
            model = RandomForestRegressor(n_estimators=50, random_state=42)
        
        model.fit(X_train, y_train)
        prediction = model.predict([tomorrow_features])[0]
        prediction = max(1, min(capacity, round(prediction)))
        
        return "Predicted", len(resource_data), prediction
        
    except Exception as e:
        avg_guests = resource_data['guests'].mean()
        prediction = max(1, min(capacity, round(avg_guests)))
        return "Average-based (model error)", len(resource_data), prediction

def process_all_data():
    """Process all data and store in global variable"""
    global processed_data, data_initialized
    
    try:
        print("Starting data processing...")
        
        # Fetch raw data
        bookings_data = get_bookings()
        resources_data = get_resources()
        users_data = get_users()

        # Check if we have data
        if not bookings_data.get('data') or not resources_data.get('data'):
            processed_data = {
                'error': 'No data available from API',
                'last_updated': datetime.now().isoformat()
            }
            return False

        # Convert to pandas DataFrame
        bookings_df = pd.DataFrame(bookings_data["data"])
        resources_df = pd.DataFrame(resources_data["data"])
        users_df = pd.DataFrame(users_data["data"])

        print(f"Loaded {len(bookings_df)} bookings, {len(resources_df)} resources, {len(users_df)} users")

        # Convert date columns to datetime
        date_columns = ['check_in', 'check_out', 'created_at', 'updated_at']
        for col in date_columns:
            if col in bookings_df.columns:
                bookings_df[col] = pd.to_datetime(bookings_df[col], errors='coerce')

        for col in ['created_at', 'updated_at']:
            if col in resources_df.columns:
                resources_df[col] = pd.to_datetime(resources_df[col], errors='coerce')
            if col in users_df.columns:
                users_df[col] = pd.to_datetime(users_df[col], errors='coerce')

        # Ensure numeric columns
        numeric_columns = {
            'bookings': ['guests', 'amount'],
            'resources': ['capacity', 'day_rate', 'night_rate']
        }
        
        bookings_df['guests'] = pd.to_numeric(bookings_df['guests'], errors='coerce')
        bookings_df['amount'] = pd.to_numeric(bookings_df['amount'], errors='coerce')
        resources_df['capacity'] = pd.to_numeric(resources_df['capacity'], errors='coerce')
        resources_df['day_rate'] = pd.to_numeric(resources_df['day_rate'], errors='coerce')
        resources_df['night_rate'] = pd.to_numeric(resources_df['night_rate'], errors='coerce')

        # Fill NaN values
        bookings_df['guests'] = bookings_df['guests'].fillna(0)
        bookings_df['amount'] = bookings_df['amount'].fillna(0)
        resources_df['capacity'] = resources_df['capacity'].fillna(4)
        resources_df['day_rate'] = resources_df['day_rate'].fillna(2000)
        resources_df['night_rate'] = resources_df['night_rate'].fillna(2500)

        # === BASIC ANALYSIS ===
        # Booking status distribution
        status_counts = bookings_df['status'].value_counts().to_dict() if 'status' in bookings_df.columns else {}
        payment_counts = bookings_df['payment_status'].value_counts().to_dict() if 'payment_status' in bookings_df.columns else {}
        rate_counts = bookings_df['rate'].value_counts().to_dict() if 'rate' in bookings_df.columns else {}

        # Revenue analysis
        total_revenue = bookings_df['amount'].sum()
        average_amount = bookings_df['amount'].mean() if len(bookings_df) > 0 else 0
        
        revenue_by_resource = {}
        resource_bookings = {}
        
        if 'resource_name' in bookings_df.columns:
            revenue_by_resource = bookings_df.groupby('resource_name')['amount'].sum().sort_values(ascending=False).to_dict()
            resource_bookings = bookings_df['resource_name'].value_counts().to_dict()
        
        revenue_by_rate_type = bookings_df.groupby('rate')['amount'].sum().to_dict() if 'rate' in bookings_df.columns else {}

        # User analysis
        role_counts = users_df['role'].value_counts().to_dict() if 'role' in users_df.columns else {}
        user_status_counts = users_df['status'].value_counts().to_dict() if 'status' in users_df.columns else {}

        # === TIME SERIES ANALYSIS ===
        if 'check_in' in bookings_df.columns:
            bookings_df['check_in_date'] = bookings_df['check_in'].dt.date
            bookings_df['check_in_dayofweek'] = bookings_df['check_in'].dt.dayofweek
            bookings_df['check_in_month'] = bookings_df['check_in'].dt.month
            bookings_df['check_in_week'] = bookings_df['check_in'].dt.isocalendar().week
            bookings_df['check_in_year'] = bookings_df['check_in'].dt.year
            bookings_df['is_weekend'] = bookings_df['check_in_dayofweek'].isin([5, 6]).astype(int)

            # Daily aggregates
            daily_bookings = bookings_df.groupby('check_in_date').agg({
                'booking_id': 'count',
                'guests': 'sum',
                'amount': 'sum'
            }).reset_index()
            daily_bookings.columns = ['date', 'daily_bookings', 'total_guests', 'daily_revenue']
            daily_bookings['avg_guests_per_booking'] = daily_bookings['total_guests'] / daily_bookings['daily_bookings']
            daily_bookings = daily_bookings.replace([np.inf, -np.inf], 0).fillna(0)

            # Monthly patterns
            monthly_patterns = bookings_df.groupby('check_in_month').agg({
                'booking_id': 'count',
                'guests': 'sum',
                'amount': 'sum',
                'resource_name': 'nunique'
            }).reset_index()
            monthly_patterns.columns = ['month', 'bookings', 'total_guests', 'revenue', 'unique_resources']
            monthly_patterns['avg_guests'] = monthly_patterns.apply(
                lambda x: x['total_guests'] / x['bookings'] if x['bookings'] > 0 else 0, axis=1
            )

            # Day-of-week patterns
            dow_patterns = bookings_df.groupby('check_in_dayofweek').agg({
                'booking_id': 'count',
                'guests': 'sum',
                'amount': 'sum'
            }).reset_index()
            dow_patterns.columns = ['dayofweek', 'bookings', 'total_guests', 'revenue']
            day_names = {0: 'Monday', 1: 'Tuesday', 2: 'Wednesday', 3: 'Thursday', 4: 'Friday', 5: 'Saturday', 6: 'Sunday'}
            dow_patterns['day_name'] = dow_patterns['dayofweek'].map(day_names)
            dow_patterns['avg_guests'] = dow_patterns.apply(
                lambda x: x['total_guests'] / x['bookings'] if x['bookings'] > 0 else 0, axis=1
            )
        else:
            # Create empty dataframes if no check_in column
            daily_bookings = pd.DataFrame(columns=['date', 'daily_bookings', 'total_guests', 'daily_revenue', 'avg_guests_per_booking'])
            monthly_patterns = pd.DataFrame(columns=['month', 'bookings', 'total_guests', 'revenue', 'unique_resources', 'avg_guests'])
            dow_patterns = pd.DataFrame(columns=['dayofweek', 'bookings', 'total_guests', 'revenue', 'day_name', 'avg_guests'])

        # === PREDICTION MODELS ===
        # Feature engineering
        booking_features = create_prediction_features(bookings_df, resources_df)
        
        # Encode categorical variables
        label_encoders = {}
        categorical_columns = ['resource_name', 'rate']
        for col in categorical_columns:
            if col in booking_features.columns:
                le = LabelEncoder()
                booking_features[f'{col}_encoded'] = le.fit_transform(booking_features[col].astype(str))
                label_encoders[col] = le

        # Guest prediction model
        feature_columns = [
            'resource_name_encoded', 'capacity', 'day_rate_x', 'night_rate_x', 
            'dayofweek', 'month', 'is_weekend', 'is_holiday_season', 'is_day_rate',
            'monthly_avg'
        ]
        
        # Filter out columns that might not exist
        available_features = [col for col in feature_columns if col in booking_features.columns]
        
        model_performance = {}
        feature_importance_data = {}

        if len(available_features) > 0 and len(booking_features) > 10:
            X = booking_features[available_features]
            y = booking_features['guests']

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            mae = mean_absolute_error(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)

            model_performance = {
                'mae': float(mae),
                'mse': float(mse),
                'r2': float(r2),
                'training_samples': len(X_train),
                'testing_samples': len(X_test)
            }

            # Feature importance
            feature_importance = pd.DataFrame({
                'feature': available_features,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            feature_importance_data = feature_importance.to_dict('records')

        # === TOMORROW'S PREDICTIONS ===
        all_resources = resources_df['resource_name'].unique() if 'resource_name' in resources_df.columns else []
        predictions = []

        for resource in all_resources:
            status, data_points, predicted_guests = predict_tomorrow_guests(resource, bookings_df, resources_df)
            
            resource_info = resources_df[resources_df['resource_name'] == resource]
            capacity = resource_info['capacity'].iloc[0] if len(resource_info) > 0 else "Unknown"
            
            resource_bookings_data = bookings_df[bookings_df['resource_name'] == resource]
            historical_avg = resource_bookings_data['guests'].mean() if len(resource_bookings_data) > 0 else 0
            
            prediction_data = {
                'resource_name': resource,
                'capacity': float(capacity) if capacity != "Unknown" else None,
                'historical_bookings': len(resource_bookings_data),
                'historical_avg_guests': round(historical_avg, 1) if historical_avg > 0 else None,
                'prediction_status': status,
                'predicted_guests_tomorrow': predicted_guests
            }
            
            if predicted_guests and capacity != "Unknown" and capacity > 0:
                prediction_data['utilization_rate'] = round((predicted_guests / capacity * 100), 1)
            else:
                prediction_data['utilization_rate'] = None
                
            predictions.append(prediction_data)

        # === BUSINESS INSIGHTS ===
        total_bookings = len(bookings_df)
        confirmed_bookings = len(bookings_df[bookings_df['status'] == 'confirmed']) if 'status' in bookings_df.columns else 0
        pending_bookings = len(bookings_df[bookings_df['status'] == 'pending']) if 'status' in bookings_df.columns else 0
        
        day_bookings = len(bookings_df[bookings_df['rate'] == 'day']) if 'rate' in bookings_df.columns else 0
        night_bookings = len(bookings_df[bookings_df['rate'] == 'night']) if 'rate' in bookings_df.columns else 0

        # Peak analysis
        peak_month_data = None
        peak_day_data = None
        
        if len(monthly_patterns) > 0:
            peak_month = monthly_patterns.loc[monthly_patterns['bookings'].idxmax()]
            peak_month_data = {
                'month': int(peak_month['month']),
                'bookings': int(peak_month['bookings'])
            }
            
        if len(dow_patterns) > 0:
            peak_day = dow_patterns.loc[dow_patterns['bookings'].idxmax()]
            peak_day_data = {
                'day_name': peak_day['day_name'],
                'bookings': int(peak_day['bookings'])
            }

        # Store all processed data
        processed_data = {
            'summary': {
                'total_bookings': total_bookings,
                'confirmed_bookings': confirmed_bookings,
                'pending_bookings': pending_bookings,
                'total_revenue': float(total_revenue),
                'average_booking_value': float(average_amount),
                'day_bookings': day_bookings,
                'night_bookings': night_bookings,
                'total_resources': len(resources_df),
                'total_users': len(users_df)
            },
            'distributions': {
                'booking_status': status_counts,
                'payment_status': payment_counts,
                'rate_type': rate_counts,
                'user_roles': role_counts,
                'user_status': user_status_counts
            },
            'revenue_analysis': {
                'total_revenue': float(total_revenue),
                'average_amount': float(average_amount),
                'by_resource': revenue_by_resource,
                'by_rate_type': revenue_by_rate_type
            },
            'resource_analysis': {
                'popularity': resource_bookings,
                'revenue_by_resource': revenue_by_resource
            },
            'time_series': {
                'daily_bookings': daily_bookings.to_dict('records'),
                'monthly_patterns': monthly_patterns.to_dict('records'),
                'dow_patterns': dow_patterns.to_dict('records')
            },
            'predictions': {
                'tomorrow_predictions': predictions,
                'model_performance': model_performance,
                'feature_importance': feature_importance_data
            },
            'business_insights': {
                'peak_month': peak_month_data,
                'peak_day': peak_day_data,
                'high_demand_resources': [pred for pred in predictions if pred.get('utilization_rate', 0) > 70],
                'promotion_opportunities': [pred for pred in predictions if pred.get('utilization_rate', 0) < 30]
            },
            'raw_data_samples': {
                'bookings': bookings_df.head(10).replace({np.nan: None}).to_dict('records'),
                'resources': resources_df.head(10).replace({np.nan: None}).to_dict('records'),
                'users': users_df.head(10).replace({np.nan: None}).to_dict('records')
            },
            'last_updated': datetime.now().isoformat()
        }

        data_initialized = True
        print("Data processing completed successfully!")
        return True

    except Exception as e:
        print(f"Error processing data: {str(e)}")
        import traceback
        traceback.print_exc()
        
        processed_data = {
            'error': str(e),
            'last_updated': datetime.now().isoformat()
        }
        return False

# Routes
@app.route('/api/dashboard-data', methods=['GET'])
def get_dashboard_data():
    """Main endpoint to get all processed data for the dashboard"""
    if not data_initialized:
        success = process_all_data()
    else:
        success = True
    
    if success and 'error' not in processed_data:
        return jsonify({
            'success': True,
            'data': processed_data,
            'message': 'Data processed successfully'
        })
    else:
        return jsonify({
            'success': False,
            'error': processed_data.get('error', 'Unknown error'),
            'message': 'Failed to process data'
        }), 500

@app.route('/api/refresh-data', methods=['POST'])
def refresh_data():
    """Force refresh of all data"""
    success = process_all_data()
    
    if success and 'error' not in processed_data:
        return jsonify({
            'success': True,
            'message': 'Data refreshed successfully',
            'last_updated': processed_data.get('last_updated')
        })
    else:
        return jsonify({
            'success': False,
            'error': processed_data.get('error', 'Unknown error'),
            'message': 'Failed to refresh data'
        }), 500

@app.route('/api/predictions/tomorrow', methods=['GET'])
def get_tomorrow_predictions():
    """Get only tomorrow's predictions"""
    if not data_initialized:
        process_all_data()
    
    return jsonify({
        'success': 'error' not in processed_data,
        'predictions': processed_data.get('predictions', {}).get('tomorrow_predictions', []),
        'last_updated': processed_data.get('last_updated')
    })

@app.route('/api/analytics/summary', methods=['GET'])
def get_analytics_summary():
    """Get analytics summary"""
    if not data_initialized:
        process_all_data()
    
    return jsonify({
        'success': 'error' not in processed_data,
        'summary': processed_data.get('summary', {}),
        'distributions': processed_data.get('distributions', {}),
        'business_insights': processed_data.get('business_insights', {}),
        'last_updated': processed_data.get('last_updated')
    })

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'data_available': data_initialized,
        'data_initialized': data_initialized
    })

@app.route('/')
def home():
    """Home page with API information"""
    return """
    <h1>Bato Spring Resort Analytics API</h1>
    <p>Available endpoints:</p>
    <ul>
        <li><a href="/api/dashboard-data">/api/dashboard-data</a> - Complete dashboard data</li>
        <li><a href="/api/predictions/tomorrow">/api/predictions/tomorrow</a> - Tomorrow's predictions</li>
        <li><a href="/api/analytics/summary">/api/analytics/summary</a> - Analytics summary</li>
        <li><a href="/api/health">/api/health</a> - Health check</li>
    </ul>
    <p>Use POST <a href="/api/refresh-data">/api/refresh-data</a> to refresh data</p>
    """

# Initialize data on startup
with app.app_context():
    print("Initializing data on startup...")
    process_all_data()

if __name__ == '__main__':
    app.run(debug=True, port=5000, host='0.0.0.0')