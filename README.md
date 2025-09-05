
# 🚀 Smart Stock Analysis RAG Application

A sophisticated stock analysis application powered by **Ollama Gemma models**, **LangGraph multi-agent framework**, and **RAG (Retrieval-Augmented Generation)** for intelligent investment recommendations.

## 🎯 Features

### 🤖 **Dual-Agent Architecture**
- **StockAnalysisAgent**: Technical analysis, price patterns, indicators (RSI, MACD, SMA, EMA)
- **MarketResearchAgent**: Economic context, sector trends, investment recommendations

### 🧠 **RAG-Powered Intelligence**
- **Vector Store**: FAISS with Ollama Gemma embeddings for semantic search
- **Context Retrieval**: Finds relevant technical and fundamental data
- **Smart Analysis**: Combines historical patterns with current market context

### 📊 **Comprehensive Analytics**
- **Technical Indicators**: SMA/EMA, MACD, RSI, Bollinger Bands, Volatility
- **Market Context**: Economic indicators, sector performance, risk assessment
- **Investment Guidance**: Entry points, price targets, stop-losses, position sizing

### 🎨 **Interactive Web Interface**
- **Real-time Charts**: Candlestick charts with technical overlays
- **Dynamic Analysis**: Upload CSV data and get instant recommendations
- **Market Dashboard**: Economic indicators and risk factors visualization

## 🛠️ Technology Stack

- **LLM**: Ollama Gemma (2B/9B parameter models)
- **Embeddings**: Ollama Gemma embeddings
- **Framework**: LangGraph for multi-agent orchestration
- **Vector DB**: FAISS for similarity search
- **Frontend**: Streamlit with Plotly charts
- **Data Processing**: Pandas, NumPy for financial calculations

## 📋 Prerequisites

### 1. Install Ollama
```bash
# macOS/Linux
curl -fsSL https://ollama.com/install.sh | sh

# Windows - Download from https://ollama.com/download
```

### 2. Pull Gemma Models
```bash
# Pull the models (choose based on your system capabilities)
ollama pull gemma2:2b    # Recommended - 2B parameter model
ollama pull gemma2:9b    # Alternative - 9B parameter model (requires more RAM)
ollama pull gemma:2b     # Legacy Gemma v1
ollama pull gemma:7b     # Legacy Gemma v1 7B
```

### 3. Start Ollama Service
```bash
# Start Ollama server (usually runs automatically after installation)
ollama serve
```

## 🚀 Installation & Setup

### 1. Clone Repository
```bash
git clone https://github.com/your-repo/smart-stock-analysis-rag.git
cd smart-stock-analysis-rag
```

### 2. Install Python Dependencies
```bash
pip install -r requirements.txt
```

**requirements.txt:**
```
langgraph>=0.0.45
langchain>=0.1.0
faiss-cpu>=1.7.4
pandas>=2.0.0
numpy>=1.24.0
streamlit>=1.28.0
plotly>=5.15.0
yfinance>=0.2.0
requests>=2.31.0
```

### 3. Verify Ollama Connection
```bash
# Test if Ollama is running and models are available
curl http://localhost:11434/api/tags
```

### 4. Run the Application
```bash
streamlit run stock_analysis_app.py
```

## 📊 Usage Guide

### 1. **Prepare Your Data**
Create a CSV file with the following columns:
```csv
Date,Open,High,Low,Close,Volume
2023-01-01,150.00,152.50,149.00,151.20,1000000
2023-01-02,151.20,153.00,150.50,152.80,1200000
...
```

### 2. **Configure Settings**
- **Ollama URL**: Default `http://localhost:11434`
- **Model Selection**: Choose from available Gemma models
- **Connection Test**: Verify model availability

### 3. **Upload & Analyze**
- Upload your stock data CSV file
- Enter the stock symbol (e.g., AAPL, GOOGL, MSFT)
- Click "🔍 Analyze Stock" for comprehensive analysis

### 4. **Review Results**
- **Price Charts**: Interactive candlestick charts with technical indicators
- **Technical Analysis**: RSI, MACD, moving averages analysis
- **Market Context**: Economic indicators and sector trends
- **Investment Recommendation**: Specific price targets and risk assessment

## 🔧 Configuration Options

### Model Configuration
```python
# In your code or environment variables
OLLAMA_BASE_URL = "http://localhost:11434"
GEMMA_MODEL = "gemma2:2b"  # or "gemma2:9b", "gemma:7b"
```

### Performance Tuning
- **gemma2:2b**: Fast, lower resource usage (~2GB RAM)
- **gemma2:9b**: Better accuracy, higher resource usage (~6GB RAM)
- **Temperature**: 0.7 (default) - adjust for creativity vs consistency

## 📁 Project Structure

```
smart-stock-analysis-rag/
├── stock_analysis_app.py       # Main application file
├── requirements.txt            # Python dependencies
├── README.md                  # This file
├── sample_data/               # Sample stock data files
│   ├── AAPL_sample.csv
│   └── GOOGL_sample.csv
└── docs/                      # Documentation
    ├── API_REFERENCE.md
    └── TROUBLESHOOTING.md
```

## 🐛 Troubleshooting

### Common Issues

#### 1. **Ollama Connection Failed**
```bash
# Check if Ollama is running
ps aux | grep ollama

# Restart Ollama
ollama serve
```

#### 2. **Model Not Found**
```bash
# List available models
ollama list

# Pull required model
ollama pull gemma2:2b
```

#### 3. **Memory Issues**
- Use smaller model: `gemma2:2b` instead of `gemma2:9b`
- Reduce batch size in vector operations
- Close other applications to free RAM

#### 4. **Slow Performance**
- Use GPU acceleration if available: `ollama run gemma2:2b --gpu`
- Reduce context window size in model options
- Use smaller embedding dimensions

### Error Messages

| Error | Solution |
|-------|----------|
| "Cannot connect to Ollama" | Ensure Ollama is running on localhost:11434 |
| "Model not found" | Pull the model: `ollama pull gemma2:2b` |
| "Timeout error" | Model is loading, wait or use smaller model |
| "Memory error" | Switch to `gemma2:2b` or free up system RAM |

## 🔍 API Reference

### StockAnalysisWorkflow

```python
from stock_analysis_app import StockAnalysisWorkflow

# Initialize with custom settings
workflow = StockAnalysisWorkflow(
    model_name="gemma2:2b",
    base_url="http://localhost:11434"
)

# Analyze stock file
results = workflow.analyze_stock_file("AAPL_data.csv", "AAPL")

# Access results
print(results["stock_analysis"])      # Technical analysis
print(results["market_context"])      # Economic context
print(results["recommendation"])      # Investment advice
```

### OllamaGemmaLLM

```python
from stock_analysis_app import OllamaGemmaLLM

# Initialize LLM
llm = OllamaGemmaLLM(
    model="gemma2:2b",
    base_url="http://localhost:11434",
    temperature=0.7
)

# Check model availability
is_available = llm.check_model_availability()

# Generate response
response = llm._call("Analyze this stock pattern...")
```

## 🎯 Advanced Usage

### Custom Agent Development

```python
class CustomAnalysisAgent:
    def __init__(self, llm: OllamaGemmaLLM):
        self.llm = llm
        self.name = "CustomAgent"
    
    def custom_analysis(self, data: Dict[str, Any]) -> str:
        prompt = f"Custom analysis prompt: {data}"
        return self.llm._call(prompt)

# Add to workflow
workflow.custom_agent = CustomAnalysisAgent(workflow.llm)
```

### Batch Processing

```python
import glob

# Process multiple stock files
stock_files = glob.glob("data/*.csv")
results = {}

for file_path in stock_files:
    symbol = Path(file_path).stem
    results[symbol] = workflow.analyze_stock_file(file_path, symbol)
```

## 📈 Performance Benchmarks

| Model | Speed | Memory | Quality |
|-------|-------|--------|---------|
| gemma2:2b | ⚡⚡⚡ | 2GB | ⭐⭐⭐ |
| gemma2:9b | ⚡⚡ | 6GB | ⭐⭐⭐⭐ |
| gemma:7b | ⚡ | 4GB | ⭐⭐⭐⭐ |

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/new-feature`
3. Commit changes: `git commit -am 'Add new feature'`
4. Push to branch: `git push origin feature/new-feature`
5. Submit a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Ollama Team**: For making local LLM deployment simple
- **Google**: For the Gemma model family
- **LangGraph**: For the multi-agent framework
- **Streamlit**: For the intuitive web interface

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/your-repo/issues)
- **Discussions**: [GitHub Discussions](https://github.com/your-repo/discussions)
- **Email**: support@yourproject.com

## 🗺️ Roadmap

- [ ] **Real-time Data Integration**: Live market data feeds
- [ ] **Advanced ML Models**: LSTM/Transformer for price prediction
- [ ] **Portfolio Analysis**: Multi-stock portfolio optimization
- [ ] **Alert System**: Price target and risk notifications
- [ ] **Mobile App**: React Native companion app
- [ ] **Cloud Deployment**: Docker containerization and AWS deployment

---

**⭐ If you find this project helpful, please give it a star on GitHub!**

## 📊 Sample Output

```
🎯 Investment Recommendation for AAPL:

📈 Technical Analysis:
- Current Price: $175.43
- RSI: 62.3 (Neutral territory)
- MACD: Bullish crossover detected
- Support Level: $168.50
- Resistance Level: $182.00

💰 Price Recommendation:
- Entry Range: $170.00 - $173.00
- Target Price (12M): $195.00
- Stop Loss: $162.00
- Position Size: 2-3% of portfolio
- Strategy: Dollar-cost averaging over 2-4 weeks

⚠️ Risk Factors:
- Market volatility due to Fed policy
- Sector rotation risks
- Earnings uncertainty

🎯 Confidence Score: 78/100
```
## 📦 Core Dependencies

### LangGraph & LangChain Ecosystem
- `langgraph>=0.0.45` — Multi-agent workflow framework
- `langchain>=0.1.0` — Core LangChain functionality
- `langchain-core>=0.1.0` — Base abstractions
- `langchain-community>=0.0.20` — Community integrations

### Vector Store & Search
- `faiss-cpu>=1.7.4` — Vector similarity search (CPU version)

### Data Processing
- `pandas>=2.0.0` — Data manipulation and analysis
- `numpy>=1.24.0` — Numerical computations

### Web Interface
- `streamlit>=1.28.0` — Web application framework
- `plotly>=5.15.0` — Interactive charts and visualizations

### Financial & Network
- `yfinance>=0.2.0` — Yahoo Finance data (for sample data generation)
- `requests>=2.31.0` — HTTP requests for Ollama API

### Utilities
- `python-dateutil>=2.8.2` — Date/time utilities
- `pytz>=2023.3` — Timezone handling

---

## 🚀 Installation Commands

### Basic Installation
```bash
pip install -r requirements.txt
```

### Development Installation
```bash
pip install -r requirements.txt
pip install pytest black flake8  # For development
```

### GPU-Accelerated FAISS (Optional)
If you have a GPU and want faster vector operations:
```bash
pip uninstall faiss-cpu
pip install faiss-gpu
```

---

## 📝 Notes

- **Python Version:** Requires Python 3.8+
- **Ollama:** The application uses HTTP requests to communicate with Ollama, so no additional Python client is required.
- **Optional Dependencies:** Development tools (`pytest`, `black`, `flake8`) are commented for production deployments.
- **Version Constraints:** Minimum versions specified