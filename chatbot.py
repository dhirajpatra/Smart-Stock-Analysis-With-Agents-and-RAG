# Streamlit UI Application
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from stock_analysis_workflow import StockAnalysisWorkflow

def create_streamlit_app():
    """Create Streamlit web application"""
    st.set_page_config(
        page_title="Smart Stock Analysis RAG",
        page_icon="📈",
        layout="wide"
    )
    
    st.title("🚀 Smart Stock Analysis with RAG")
    st.markdown("**Powered by Gemma 3 & LangGraph**")
    
    # Sidebar
    st.sidebar.header("Configuration")
    
    # Initialize workflow
    if 'workflow' not in st.session_state:
        st.session_state.workflow = StockAnalysisWorkflow()
    
    # File upload
    uploaded_file = st.sidebar.file_uploader(
        "Upload Stock Data CSV",
        type=['csv'],
        help="Upload your stock price data (Date, Open, High, Low, Close, Volume)"
    )
    
    stock_symbol = st.sidebar.text_input(
        "Stock Symbol",
        value="AAPL",
        help="Enter the stock symbol (e.g., AAPL, GOOGL, MSFT)"
    )
    
    if uploaded_file is not None and stock_symbol:
        # Save uploaded file
        with open(f"temp_{stock_symbol}.csv", "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        if st.sidebar.button("🔍 Analyze Stock", type="primary"):
            with st.spinner("Analyzing stock data..."):
                try:
                    # Run analysis
                    results = st.session_state.workflow.analyze_stock_file(
                        f"temp_{stock_symbol}.csv",
                        stock_symbol
                    )
                    
                    # Display results
                    col1, col2 = st.columns([2, 1])
                    
                    with col1:
                        st.subheader("📊 Stock Price Chart")
                        
                        # Create price chart
                        df = results["stock_data"].data
                        fig = go.Figure()
                        
                        # Candlestick chart if OHLC data available
                        if all(col in df.columns for col in ['open', 'high', 'low', 'close']):
                            fig.add_trace(go.Candlestick(
                                x=df.index,
                                open=df['open'],
                                high=df['high'],
                                low=df['low'],
                                close=df['close'],
                                name=stock_symbol
                            ))
                        else:
                            # Line chart for close prices
                            close_col = 'close' if 'close' in df.columns else df.columns[0]
                            fig.add_trace(go.Scatter(
                                x=df.index,
                                y=df[close_col],
                                mode='lines',
                                name=stock_symbol
                            ))
                        
                        # Add moving averages
                        if 'sma_20' in df.columns:
                            fig.add_trace(go.Scatter(
                                x=df.index,
                                y=df['sma_20'],
                                mode='lines',
                                name='SMA 20',
                                line=dict(color='orange')
                            ))
                        
                        if 'sma_50' in df.columns:
                            fig.add_trace(go.Scatter(
                                x=df.index,
                                y=df['sma_50'],
                                mode='lines',
                                name='SMA 50',
                                line=dict(color='red')
                            ))
                        
                        fig.update_layout(
                            title=f"{stock_symbol} Price Chart",
                            xaxis_title="Date",
                            yaxis_title="Price ($)",
                            height=500
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                    
                    with col2:
                        st.subheader("📋 Market Context")
                        market_ctx = results["market_context"]
                        
                        st.metric("Interest Rates", market_ctx.economic_indicators["interest_rates"])
                        st.metric("Inflation Rate", market_ctx.economic_indicators["inflation_rate"])
                        st.metric("GDP Growth", market_ctx.economic_indicators["gdp_growth"])
                        
                        st.subheader("⚠️ Risk Factors")
                        for risk in market_ctx.risk_factors:
                            st.write(f"• {risk}")
                    
                    # Technical Analysis
                    st.subheader("🔧 Technical Analysis")
                    st.write(results["stock_analysis"])
                    
                    # Final Recommendation
                    st.subheader("💡 Investment Recommendation")
                    st.success(results["recommendation"])
                    
                    # Additional metrics
                    col3, col4, col5 = st.columns(3)
                    
                    with col3:
                        latest_price = df.iloc[-1].get('close', 'N/A')
                        st.metric("Current Price", f"${latest_price}")
                    
                    with col4:
                        if 'rsi' in df.columns:
                            rsi_value = df['rsi'].iloc[-1]
                            st.metric("RSI", f"{rsi_value:.1f}")
                    
                    with col5:
                        if 'volatility' in df.columns:
                            vol_value = df['volatility'].iloc[-1]
                            st.metric("Volatility", f"{vol_value:.2f}")
                    
                except Exception as e:
                    st.error(f"Error analyzing stock: {str(e)}")
    
    # Sample data section
    st.sidebar.markdown("---")
    if st.sidebar.button("📝 Generate Sample Data"):
        # Generate sample stock data
        dates = pd.date_range(start='2023-01-01', end='2024-01-01', freq='D')
        np.random.seed(42)
        
        prices = []
        price = 100
        for _ in dates:
            change = np.random.normal(0, 2)
            price += change
            prices.append(max(price, 1))  # Ensure positive prices
        
        sample_data = pd.DataFrame({
            'Date': dates,
            'Open': [p * (1 + np.random.uniform(-0.02, 0.02)) for p in prices],
            'High': [p * (1 + abs(np.random.uniform(0, 0.03))) for p in prices],
            'Low': [p * (1 - abs(np.random.uniform(0, 0.03))) for p in prices],
            'Close': prices,
            'Volume': [np.random.randint(1000000, 10000000) for _ in prices]
        })
        
        csv_data = sample_data.to_csv(index=False)
        st.sidebar.download_button(
            label="Download Sample CSV",
            data=csv_data,
            file_name=f"sample_{stock_symbol}_data.csv",
            mime="text/csv"
        )

if __name__ == "__main__":
    # For Streamlit app
    create_streamlit_app()
    
    # For standalone usage example
    # workflow = StockAnalysisWorkflow(model_name="gemma2:2b", base_url="http://localhost:11434")
    # results = workflow.analyze_stock_file("your_stock_data.csv", "AAPL")
    # print(results["recommendation"])