import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import yfinance as yf
import requests
import json
from typing import List, Dict, Any, Optional
import asyncio
from dataclasses import dataclass
from pathlib import Path

# LangGraph and LangChain imports
from langgraph.graph import Graph, END
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain.llms.base import LLM
from langchain.callbacks.manager import CallbackManagerForLLMRun

# Install required packages:
# pip install langgraph langchain faiss-cpu sentence-transformers yfinance requests pandas numpy streamlit plotly

@dataclass
class StockData:
    symbol: str
    data: pd.DataFrame
    company_name: str
    sector: str

@dataclass
class MarketContext:
    economic_indicators: Dict[str, Any]
    sector_trends: Dict[str, Any]
    market_sentiment: str
    risk_factors: List[str]

class GemmaEmbeddingModel:
    """Wrapper for Gemma embedding model"""
    def __init__(self):
        # Using sentence-transformers as proxy for Gemma embeddings
        # In production, replace with actual Gemma embedding API
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.embeddings.embed_documents(texts)
    
    def embed_query(self, text: str) -> List[float]:
        return self.embeddings.embed_query(text)

class SmallGemma3LLM(LLM):
    """Wrapper for Small Gemma 3 model"""
    
    def __init__(self, api_endpoint: str = None):
        super().__init__()
        # In production, use actual Gemma 3 API endpoint
        self.api_endpoint = api_endpoint or "http://localhost:8000/generate"
    
    @property
    def _llm_type(self) -> str:
        return "gemma3"
    
    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
    ) -> str:
        # Mock implementation - replace with actual Gemma 3 API call
        try:
            response = requests.post(
                self.api_endpoint,
                json={"prompt": prompt, "max_tokens": 512, "temperature": 0.7},
                timeout=30
            )
            if response.status_code == 200:
                return response.json().get("text", "")
            else:
                return self._fallback_response(prompt)
        except:
            return self._fallback_response(prompt)
    
    def _fallback_response(self, prompt: str) -> str:
        """Fallback response when Gemma API is not available"""
        if "stock analysis" in prompt.lower():
            return """Based on the analysis:
            - Current stock shows moderate volatility
            - Technical indicators suggest neutral to slightly bullish trend
            - Consider dollar-cost averaging approach
            - Monitor key support and resistance levels
            - Recommended entry points based on moving averages"""
        return "Analysis pending. Please ensure Gemma 3 model is properly configured."

class StockDataProcessor:
    """Processes and prepares stock data for analysis"""
    
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
    
    def process_csv_data(self, file_path: str, symbol: str) -> StockData:
        """Process uploaded CSV stock data"""
        df = pd.read_csv(file_path)
        
        # Standardize column names
        df.columns = df.columns.str.lower().str.replace(' ', '_')
        date_cols = ['date', 'timestamp', 'time']
        for col in date_cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col])
                df.set_index(col, inplace=True)
                break
        
        # Calculate technical indicators
        df = self._calculate_technical_indicators(df)
        
        # Get company info (mock - replace with actual API)
        company_name = f"{symbol} Corporation"
        sector = "Technology"  # Default sector
        
        return StockData(symbol=symbol, data=df, company_name=company_name, sector=sector)
    
    def _calculate_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate technical indicators"""
        # Ensure we have required columns
        close_col = 'close' if 'close' in df.columns else df.columns[0]
        
        # Moving averages
        df['sma_20'] = df[close_col].rolling(window=20).mean()
        df['sma_50'] = df[close_col].rolling(window=50).mean()
        df['ema_12'] = df[close_col].ewm(span=12).mean()
        df['ema_26'] = df[close_col].ewm(span=26).mean()
        
        # MACD
        df['macd'] = df['ema_12'] - df['ema_26']
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        
        # RSI
        delta = df[close_col].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # Volatility
        df['volatility'] = df[close_col].rolling(window=20).std()
        
        return df
    
    def create_documents(self, stock_data: StockData) -> List[Document]:
        """Create documents for vector store"""
        documents = []
        
        # Create summary statistics document
        summary_stats = stock_data.data.describe().to_string()
        documents.append(Document(
            page_content=f"Stock Summary Statistics for {stock_data.symbol}:\n{summary_stats}",
            metadata={"type": "summary", "symbol": stock_data.symbol}
        ))
        
        # Create technical analysis document
        latest_data = stock_data.data.tail(30)
        tech_analysis = f"""
        Technical Analysis for {stock_data.symbol}:
        Current Price: ${latest_data.iloc[-1].get('close', 'N/A')}
        20-day SMA: ${latest_data['sma_20'].iloc[-1]:.2f}
        50-day SMA: ${latest_data['sma_50'].iloc[-1]:.2f}
        RSI: {latest_data['rsi'].iloc[-1]:.2f}
        MACD: {latest_data['macd'].iloc[-1]:.4f}
        Current Volatility: {latest_data['volatility'].iloc[-1]:.4f}
        
        Recent trend analysis:
        - Price vs 20-day SMA: {'Above' if latest_data.iloc[-1].get('close', 0) > latest_data['sma_20'].iloc[-1] else 'Below'}
        - RSI Level: {'Overbought' if latest_data['rsi'].iloc[-1] > 70 else 'Oversold' if latest_data['rsi'].iloc[-1] < 30 else 'Neutral'}
        """
        
        documents.append(Document(
            page_content=tech_analysis,
            metadata={"type": "technical", "symbol": stock_data.symbol}
        ))
        
        return documents

class StockAnalysisAgent:
    """Agent for analyzing stock data and technical indicators"""
    
    def __init__(self, llm: SmallGemma3LLM, vector_store: FAISS):
        self.llm = llm
        self.vector_store = vector_store
        self.name = "StockAnalysisAgent"
    
    def analyze_stock(self, query: str, stock_symbol: str) -> str:
        """Analyze stock data based on query"""
        # Retrieve relevant documents
        docs = self.vector_store.similarity_search(
            f"{query} {stock_symbol}",
            k=3
        )
        
        context = "\n\n".join([doc.page_content for doc in docs])
        
        prompt = f"""
        As a stock analysis expert, analyze the following stock data and provide insights:
        
        Query: {query}
        Stock Symbol: {stock_symbol}
        
        Relevant Data:
        {context}
        
        Please provide:
        1. Technical analysis summary
        2. Key price levels (support/resistance)
        3. Risk assessment
        4. Short-term outlook
        
        Analysis:
        """
        
        return self.llm._call(prompt)

class MarketResearchAgent:
    """Agent for researching market conditions and economic factors"""
    
    def __init__(self, llm: SmallGemma3LLM):
        self.llm = llm
        self.name = "MarketResearchAgent"
    
    def research_market_context(self, stock_symbol: str, sector: str) -> MarketContext:
        """Research market conditions and economic factors"""
        
        # Mock market data - in production, integrate with real APIs
        economic_indicators = {
            "interest_rates": "5.25%",
            "inflation_rate": "3.2%",
            "gdp_growth": "2.1%",
            "unemployment_rate": "3.8%"
        }
        
        sector_trends = {
            "sector_performance": "Outperforming S&P 500 by 2.3%",
            "sector_outlook": "Positive",
            "key_drivers": ["AI adoption", "Cloud growth", "Digital transformation"]
        }
        
        # Generate market sentiment analysis
        prompt = f"""
        Analyze the current market sentiment for {sector} sector, specifically for stocks like {stock_symbol}.
        Consider current economic conditions:
        - Interest rates: {economic_indicators['interest_rates']}
        - Inflation: {economic_indicators['inflation_rate']}
        - GDP Growth: {economic_indicators['gdp_growth']}
        
        Provide a brief market sentiment analysis (bullish/bearish/neutral) and key risk factors.
        """
        
        sentiment_analysis = self.llm._call(prompt)
        
        return MarketContext(
            economic_indicators=economic_indicators,
            sector_trends=sector_trends,
            market_sentiment=sentiment_analysis,
            risk_factors=["Market volatility", "Regulatory changes", "Economic uncertainty"]
        )
    
    def get_price_recommendation(self, stock_analysis: str, market_context: MarketContext) -> str:
        """Generate price recommendation based on analysis"""
        
        prompt = f"""
        Based on the following analysis, provide a specific price recommendation for investment:
        
        Stock Technical Analysis:
        {stock_analysis}
        
        Market Context:
        Economic Indicators: {market_context.economic_indicators}
        Sector Trends: {market_context.sector_trends}
        Market Sentiment: {market_context.market_sentiment}
        Risk Factors: {market_context.risk_factors}
        
        Please provide:
        1. Recommended entry price range
        2. Target price (12-month outlook)
        3. Stop-loss level
        4. Position sizing recommendation
        5. Investment timeline
        
        Investment Recommendation:
        """
        
        return self.llm._call(prompt)

class StockAnalysisWorkflow:
    """Main workflow orchestrator using LangGraph"""
    
    def __init__(self):
        self.llm = SmallGemma3LLM()
        self.embeddings = GemmaEmbeddingModel()
        self.processor = StockDataProcessor()
        self.vector_store = None
        self.stock_agent = None
        self.market_agent = None
        self.graph = None
        self._build_graph()
    
    def _build_graph(self):
        """Build the LangGraph workflow"""
        workflow = Graph()
        
        # Define workflow steps
        workflow.add_node("load_data", self._load_data_node)
        workflow.add_node("analyze_stock", self._analyze_stock_node)
        workflow.add_node("research_market", self._research_market_node)
        workflow.add_node("generate_recommendation", self._generate_recommendation_node)
        
        # Define workflow edges
        workflow.add_edge("load_data", "analyze_stock")
        workflow.add_edge("load_data", "research_market")
        workflow.add_edge("analyze_stock", "generate_recommendation")
        workflow.add_edge("research_market", "generate_recommendation")
        workflow.add_edge("generate_recommendation", END)
        
        # Set entry point
        workflow.set_entry_point("load_data")
        
        self.graph = workflow.compile()
    
    def _load_data_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Load and process stock data"""
        file_path = state["file_path"]
        symbol = state["symbol"]
        
        # Process stock data
        stock_data = self.processor.process_csv_data(file_path, symbol)
        
        # Create vector store
        documents = self.processor.create_documents(stock_data)
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]
        
        self.vector_store = FAISS.from_texts(
            texts=texts,
            embedding=self.embeddings,
            metadatas=metadatas
        )
        
        # Initialize agents
        self.stock_agent = StockAnalysisAgent(self.llm, self.vector_store)
        self.market_agent = MarketResearchAgent(self.llm)
        
        state.update({
            "stock_data": stock_data,
            "vector_store": self.vector_store,
            "agents_initialized": True
        })
        
        return state
    
    def _analyze_stock_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze stock technical indicators"""
        stock_data = state["stock_data"]
        
        query = f"Analyze technical indicators and price patterns for {stock_data.symbol}"
        stock_analysis = self.stock_agent.analyze_stock(query, stock_data.symbol)
        
        state["stock_analysis"] = stock_analysis
        return state
    
    def _research_market_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Research market conditions"""
        stock_data = state["stock_data"]
        
        market_context = self.market_agent.research_market_context(
            stock_data.symbol, 
            stock_data.sector
        )
        
        state["market_context"] = market_context
        return state
    
    def _generate_recommendation_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Generate final investment recommendation"""
        stock_analysis = state["stock_analysis"]
        market_context = state["market_context"]
        
        recommendation = self.market_agent.get_price_recommendation(
            stock_analysis, 
            market_context
        )
        
        state["final_recommendation"] = recommendation
        return state
    
    def analyze_stock_file(self, file_path: str, symbol: str) -> Dict[str, Any]:
        """Main method to analyze stock file"""
        initial_state = {
            "file_path": file_path,
            "symbol": symbol
        }
        
        # Run the workflow
        result = self.graph.invoke(initial_state)
        
        return {
            "stock_data": result["stock_data"],
            "stock_analysis": result["stock_analysis"],
            "market_context": result["market_context"],
            "recommendation": result["final_recommendation"]
        }

