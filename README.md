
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

# 🐳 Docker Setup Guide

Complete Docker setup for the Smart Stock Analysis RAG application with Ollama integration.

## 📋 Prerequisites

- **Docker**: Version 20.10+ ([Install Docker](https://docs.docker.com/get-docker/))
- **Docker Compose**: Version 2.0+ (included with Docker Desktop)
- **System Requirements**: 
  - RAM: 4GB+ (8GB recommended for gemma2:9b)
  - Storage: 10GB+ free space
  - CPU: x64 architecture

## 🚀 Quick Start

### 1. Clone and Navigate
```bash
git clone <your-repository>
cd smart-stock-analysis-rag
```

### 2. Build and Run
```bash
# Start all services
docker-compose up -d

# Check logs
docker-compose logs -f
```

### 3. Access Application
- **Stock Analysis App**: http://localhost:8501
- **Ollama API**: http://localhost:11434

## 🔧 Project Structure

```
smart-stock-analysis-rag/
├── docker-compose.yml          # Multi-service orchestration
├── Dockerfile                  # Python app container
├── .dockerignore              # Docker ignore rules
├── requirements.txt           # Python dependencies
├── stock_analysis_app.py      # Main application
├── sample_data/               # Sample CSV files
│   ├── AAPL_sample.csv
│   └── GOOGL_sample.csv
└── data/                      # User data directory
```

## 📦 Service Architecture

### **Ollama Service**
- **Image**: `ollama/ollama:latest`
- **Port**: 11434
- **Purpose**: Hosts Gemma models
- **Volume**: Persistent model storage

### **Ollama Setup Service**
- **Purpose**: One-time model pulling
- **Models**: Downloads `gemma2:2b` and `gemma:2b`
- **Lifecycle**: Runs once and exits

### **Stock Analysis App**
- **Build**: Custom Python image
- **Port**: 8501
- **Purpose**: Streamlit web interface
- **Dependencies**: Waits for Ollama to be ready

## 🛠️ Advanced Configuration

### **GPU Support (NVIDIA)**
Uncomment GPU configuration in `docker-compose.yml`:
```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: 1
          capabilities: [gpu]
```

**Requirements:**
- NVIDIA Docker runtime
- CUDA-compatible GPU

### **Custom Models**
Modify `ollama-setup` service to pull different models:
```yaml
command: >
  sh -c "
    ollama pull gemma2:9b &&
    ollama pull codellama:7b &&
    echo 'Custom models ready!'
  "
```

### **Resource Limits**
Add resource constraints:
```yaml
services:
  ollama:
    deploy:
      resources:
        limits:
          memory: 6G
          cpus: '4'
        reservations:
          memory: 4G
          cpus: '2'
```

## 📊 Environment Variables

### **Ollama Configuration**
```yaml
environment:
  - OLLAMA_ORIGINS=*              # Allow all origins
  - OLLAMA_HOST=0.0.0.0:11434    # Bind to all interfaces
  - OLLAMA_MAX_LOADED_MODELS=2   # Max concurrent models
  - OLLAMA_NUM_PARALLEL=4        # Parallel processing
```

### **Application Configuration**
```yaml
environment:
  - OLLAMA_BASE_URL=http://ollama:11434
  - STREAMLIT_SERVER_HEADLESS=true
  - STREAMLIT_SERVER_PORT=8501
  - STREAMLIT_SERVER_ADDRESS=0.0.0.0
```

## 🔍 Management Commands

### **Service Operations**
```bash
# Start services
docker-compose up -d

# Stop services
docker-compose down

# Restart a service
docker-compose restart stock-analysis-app

# View logs
docker-compose logs -f ollama
docker-compose logs -f stock-analysis-app

# Check status
docker-compose ps
```

### **Model Management**
```bash
# Pull additional models
docker-compose exec ollama ollama pull gemma2:9b

# List available models
docker-compose exec ollama ollama list

# Test model
docker-compose exec ollama ollama run gemma2:2b "Hello world"
```

### **Data Management**
```bash
# Copy data to container
docker cp your_data.csv stock-analysis-app:/app/data/

# Backup Ollama models
docker cp stock-analysis-ollama:/root/.ollama ./ollama_backup/

# View application logs
docker-compose exec stock-analysis-app tail -f /app/logs/app.log
```

## 📁 Volume Management

### **Persistent Volumes**
- `ollama_data`: Stores downloaded models
- `app_temp`: Temporary application data

### **Volume Commands**
```bash
# List volumes
docker volume ls

# Inspect volume
docker volume inspect stock-analysis-rag_ollama_data

# Backup volume
docker run --rm -v stock-analysis-rag_ollama_data:/data -v $(pwd):/backup alpine tar czf /backup/ollama_backup.tar.gz -C /data .

# Restore volume
docker run --rm -v stock-analysis-rag_ollama_data:/data -v $(pwd):/backup alpine tar xzf /backup/ollama_backup.tar.gz -C /data
```

## 🐛 Troubleshooting

### **Common Issues**

#### 1. **Ollama Service Not Starting**
```bash
# Check logs
docker-compose logs ollama

# Restart with fresh data
docker-compose down -v
docker-compose up -d
```

#### 2. **Model Pull Failures**
```bash
# Manual model pull
docker-compose exec ollama ollama pull gemma2:2b

# Check disk space
docker system df
docker system prune
```

#### 3. **Application Connection Issues**
```bash
# Test Ollama connectivity
docker-compose exec stock-analysis-app curl http://ollama:11434/api/tags

# Check network
docker network inspect stock-analysis-rag_stock-analysis-network
```

#### 4. **Memory Issues**
```bash
# Monitor resource usage
docker stats

# Use smaller model
docker-compose exec ollama ollama pull gemma:2b
```

### **Health Checks**
```bash
# Check service health
docker-compose ps

# Manual health check
curl http://localhost:11434/api/tags
curl http://localhost:8501/_stcore/health
```

## 🔧 Development Mode

### **Development Compose Override**
Create `docker-compose.override.yml`:
```yaml
version: '3.8'
services:
  stock-analysis-app:
    volumes:
      - .:/app
      - /app/__pycache__
    environment:
      - STREAMLIT_SERVER_RUNONSAVE=true
    command: ["streamlit", "run", "stock_analysis_app.py", "--server.runOnSave", "true"]
```

### **Development Commands**
```bash
# Start in development mode
docker-compose -f docker-compose.yml -f docker-compose.override.yml up -d

# Execute commands in running container
docker-compose exec stock-analysis-app bash

# Install additional packages
docker-compose exec stock-analysis-app pip install package-name
```

## 📊 Production Deployment

### **Production Configuration**
Create `docker-compose.prod.yml`:
```yaml
version: '3.8'
services:
  stock-analysis-app:
    deploy:
      replicas: 2
      resources:
        limits:
          memory: 2G
          cpus: '1'
    restart: always
    
  ollama:
    deploy:
      resources:
        limits:
          memory: 8G
          cpus: '4'
    restart: always
```

### **SSL/TLS Setup**
Add nginx reverse proxy:
```yaml
services:
  nginx:
    image: nginx:alpine
    ports:
      - "443:443"
      - "80:80"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf
      - ./ssl:/etc/nginx/ssl
```

## 🔐 Security Considerations

### **Network Security**
- Services communicate via internal network
- Ollama only exposed on localhost by default
- Non-root user in application container

### **Data Security**
- Temporary files in isolated volumes
- No persistent logging of sensitive data
- Configurable CORS origins

## 📈 Monitoring

### **Resource Monitoring**
```bash
# Monitor in real-time
docker stats

# Get container info
docker-compose exec ollama cat /proc/meminfo
docker-compose exec stock-analysis-app df -h
```

### **Log Monitoring**
```bash
# Follow logs
docker-compose logs -f --tail=100

# Export logs
docker-compose logs > application.log 2>&1
```

## 🔄 Updates and Maintenance

### **Update Images**
```bash
# Pull latest images
docker-compose pull

# Restart with new images
docker-compose up -d --force-recreate
```

### **Update Models**
```bash
# Pull newer model versions
docker-compose exec ollama ollama pull gemma2:2b

# Remove old models
docker-compose exec ollama ollama rm old-model-name
```

## 🚀 Scaling

### **Horizontal Scaling**
```yaml
services:
  stock-analysis-app:
    deploy:
      replicas: 3
```

### **Load Balancer**
Add HAProxy or nginx for load distribution across replicas.

---

**🎯 Need help? Check the logs first, then open an issue with the log output!**