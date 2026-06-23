import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import pickle
import warnings
warnings.filterwarnings('ignore')

# Set Page Config
st.set_page_config(page_title="Shopper Spectrum", page_icon="🛒", layout="wide")

# Custom CSS for better aesthetics
st.markdown("""
<style>
    .reportview-container {
        background: #fafafa
    }
    .sidebar .sidebar-content {
        background: #f0f2f6
    }
</style>
""", unsafe_allow_html=True)

# Load artifacts using caching
@st.cache_data
def load_raw_data():
    df = pd.read_csv('online_retail.csv', encoding='ISO-8859-1')
    return df

@st.cache_data
def load_rfm_data():
    return pd.read_csv('rfm_segmented.csv')

@st.cache_resource
def load_models():
    with open('kmeans_model.pkl', 'rb') as f:
        kmeans = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return kmeans, scaler

@st.cache_data
def load_similarity_matrix():
    return pd.read_parquet('item_similarity_matrix.parquet')

# Sidebar Navigation
st.sidebar.title("🛒 Shopper Spectrum")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigation", [
    "Home", 
    "Dataset Explorer", 
    "EDA Dashboard", 
    "Analytics & ML", 
    "Business Insights", 
    "About"
])

# Loading Data
try:
    df = load_raw_data()
    rfm = load_rfm_data()
    kmeans, scaler = load_models()
    sim_matrix = load_similarity_matrix()
    data_loaded = True
except Exception as e:
    data_loaded = False
    st.error(f"Error loading artifacts: {e}. Please ensure the Jupyter Notebook has been executed completely to generate models and datasets.")

if page == "Home":
    st.title("🛒 Shopper Spectrum: Customer Segmentation and Product Recommendations in E-Commerce")
    st.markdown("### Welcome to the Shopper Spectrum Dashboard")
    st.write("The global e-commerce industry generates vast amounts of transaction data daily, offering valuable insights into customer purchasing behaviors. Analyzing this data is essential for identifying meaningful customer segments and recommending relevant products to enhance customer experience and drive business growth.")
    st.markdown("### 🎯 Objectives")
    st.markdown('''
    - **Customer Segmentation**: Segment customers based on Recency, Frequency, and Monetary (RFM) analysis using K-Means clustering.
    - **Product Recommendations**: Recommend relevant products using item-based collaborative filtering.
    ''')
    if data_loaded:
        st.markdown("### 📊 Dataset Summary")
        st.write(f"- Total Raw Records: **{len(df):,}**")
        st.write(f"- Total Unique Customers (in RFM): **{len(rfm):,}**")

elif page == "Dataset Explorer":
    st.title("🔍 Dataset Explorer")
    if data_loaded:
        st.markdown("### Dataset Preview")
        st.dataframe(df.head(100))
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### Data Types")
            st.dataframe(df.dtypes.astype(str).reset_index().rename(columns={'index':'Column', 0:'Type'}))
        with col2:
            st.markdown("### Missing Values")
            st.dataframe(df.isnull().sum().reset_index().rename(columns={'index':'Column', 0:'Missing Count'}))
            
        st.markdown("### Basic Statistics")
        st.dataframe(df.describe())

elif page == "EDA Dashboard":
    st.title("📈 Exploratory Data Analysis (EDA)")
    if data_loaded:
        st.markdown("Interact with the raw dataset to uncover trends.")
        
        # Filtering
        countries = df['Country'].unique().tolist()
        selected_country = st.selectbox("Select Country to Filter (Top 10 by volume)", ["All"] + list(df['Country'].value_counts().head(10).index))
        
        if selected_country == "All":
            filtered_df = df
        else:
            filtered_df = df[df['Country'] == selected_country]
            
        st.markdown("---")
        col1, col2 = st.columns(2)
        
        with col1:
            # Top Products
            top_products = filtered_df.groupby('Description')['Quantity'].sum().sort_values(ascending=False).head(10)
            fig_products = px.bar(x=top_products.values, y=top_products.index, orientation='h', 
                                  title=f'Top 10 Selling Products ({selected_country})',
                                  labels={'x':'Quantity Sold', 'y':''},
                                  color_discrete_sequence=['#636EFA'])
            fig_products.update_layout(yaxis={'categoryorder':'total ascending'})
            st.plotly_chart(fig_products, use_container_width=True)
            
        with col2:
            # RFM Distributions
            fig_rfm = px.scatter_3d(rfm, x='Recency', y='Frequency', z='Monetary', color='Segment',
                                   title='3D View of Customer Segments', opacity=0.6,
                                   color_discrete_map={'High-Value':'gold', 'Regular':'royalblue', 'Occasional':'lightgreen', 'At-Risk':'tomato'})
            fig_rfm.update_layout(scene = dict(xaxis=dict(range=[0, 365]), yaxis=dict(range=[0,50]), zaxis=dict(range=[0,10000])))
            st.plotly_chart(fig_rfm, use_container_width=True)

elif page == "Analytics & ML":
    st.title("🤖 Analytics & Machine Learning")
    
    tab1, tab2 = st.tabs(["🎯 Customer Segmentation", "🛍️ Product Recommendation"])
    
    with tab1:
        st.header("Customer Segmentation Prediction")
        st.markdown("Predict the cluster for a customer based on their Recency, Frequency, and Monetary values.")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            recency = st.number_input("Recency (days since last purchase)", min_value=0, value=30)
        with col2:
            frequency = st.number_input("Frequency (number of purchases)", min_value=1, value=5)
        with col3:
            monetary = st.number_input("Monetary (total spend in £)", min_value=0.0, value=500.0)
            
        if st.button("Predict Cluster"):
            try:
                # Scale input
                input_scaled = scaler.transform([[recency, frequency, monetary]])
                cluster_id = kmeans.predict(input_scaled)[0]
                
                # We need to map cluster_id to label.
                cluster_mapping = rfm.groupby('Cluster')['Segment'].first().to_dict()
                segment = cluster_mapping.get(cluster_id, "Unknown")
                
                st.success(f"### This customer belongs to: **{segment}**")
                
                # Show average characteristics of this segment
                st.markdown(f"**Segment Characteristics in Dataset:**")
                seg_stats = rfm[rfm['Segment'] == segment][['Recency', 'Frequency', 'Monetary']].mean()
                st.write(f"- Avg Recency: {seg_stats['Recency']:.1f} days")
                st.write(f"- Avg Frequency: {seg_stats['Frequency']:.1f} purchases")
                st.write(f"- Avg Monetary: £{seg_stats['Monetary']:.2f}")
                
            except Exception as e:
                st.error(f"Prediction Error: {e}")
                
    with tab2:
        st.header("Product Recommender")
        if data_loaded:
            product_list = sim_matrix.index.tolist()
            selected_product = st.selectbox("Select or type a Product Name", product_list)
            
            if st.button("Get Recommendations"):
                st.markdown(f"### Top 5 Recommended Products for **{selected_product}**:")
                sim_scores = sim_matrix[selected_product].sort_values(ascending=False).drop(selected_product).head(5)
                
                for idx, (prod, score) in enumerate(sim_scores.items(), 1):
                    st.info(f"{idx}. **{prod}** *(Similarity: {score:.2f})*")

elif page == "Business Insights":
    st.title("💡 Business Insights & Recommendations")
    
    st.markdown("""
    ### 🎯 Customer Behavior & Strategy
    
    1. **High-Value Customers**
       - *Observation*: They purchase frequently, spend the most, and have bought recently.
       - *Action*: Offer exclusive loyalty programs, VIP early access to sales, and dedicated account managers. Keep them highly engaged.
       
    2. **Regular Customers**
       - *Observation*: Steady purchasers but not premium spenders. 
       - *Action*: Target them with cross-selling campaigns (using the recommendation engine) to increase their basket size and monetary value.
       
    3. **Occasional Customers**
       - *Observation*: Buy infrequently but haven't churned completely.
       - *Action*: Send personalized emails with product recommendations and time-limited discount codes to incentivize return visits.
       
    4. **At-Risk Customers**
       - *Observation*: High recency (haven't bought in a long time) and low frequency/monetary.
       - *Action*: Deploy win-back campaigns with high-value incentives to prevent total churn.
       
    ### 🛍️ Product Strategy
    - **Item-based Collaborative Filtering**: By displaying "Customers who bought this also bought..." on product pages, the business can drive impulse buys and increase the Average Order Value (AOV).
    """)
    
    if data_loaded:
        st.markdown("### Segment Distribution")
        seg_counts = rfm['Segment'].value_counts().reset_index()
        fig = px.pie(seg_counts, values='count', names='Segment', title='Customer Segments Breakdown',
                     color='Segment', color_discrete_map={'High-Value':'gold', 'Regular':'royalblue', 'Occasional':'lightgreen', 'At-Risk':'tomato'})
        st.plotly_chart(fig)

elif page == "About":
    st.title("ℹ️ About This Project")
    st.markdown("""
    ### Methodology
    1. **Data Preprocessing**: Handled missing values, removed negative quantities and prices, excluded cancelled orders.
    2. **RFM Analysis**: Computed Recency, Frequency, and Monetary metrics for each customer.
    3. **Customer Segmentation**: Standardized RFM values and applied K-Means Clustering. Optimal $k$ was determined via Elbow Method and Silhouette Score.
    4. **Product Recommendation**: Generated an item-item cosine similarity matrix based on user purchase history to recommend 5 similar products.
    
    ### Technologies Used
    - **Python**: Core programming language.
    - **Pandas & NumPy**: Data manipulation and numerical operations.
    - **Scikit-Learn**: Machine Learning (K-Means, StandardScaler, Cosine Similarity, Evaluation Metrics).
    - **Plotly & Seaborn**: Interactive and static data visualization.
    - **Streamlit**: Web application framework.
    """)
