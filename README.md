# AgentForge

Factory for creating and configuring LangChain agents with multiple AI provider backends (Claude, OpenAI, AWS Bedrock, Foundry).

## Overview

AgentForge is an open-source platform for creating, managing, and deploying LangChain-based AI agents. Switch between different AI providers seamlessly and configure agent behavior with persistent memory.

## Features

- **Multi-AI Provider Support**: Switch between OpenAI, Anthropic, AWS Bedrock, Foundry
- **LangChain Agent Factory**: Create agents with configurable system prompts
- **Agent Configuration Management**: Create, update, delete agent configs
- **In-Memory Chat Interface**: Interact with agents in real-time
- **Agent Memory**: Agents remember conversation history
- **Config Templates**: Reusable agent configuration presets

## Tech Stack

- **Backend**: Python FastAPI
- **AI Framework**: LangChain patterns
- **Database**: PostgreSQL + SQLAlchemy (async)
- **Migrations**: Alembic

## Quick Start

```bash
# Install dependencies
poetry install

# Set up environment
cp env .env
# Edit .env with your API keys

# Run database migrations
alembic upgrade head

# Start server
poetry run uvicorn agent_forge.main:app --reload
```

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `DATABASE_URL` | PostgreSQL connection string | `postgresql://agentforge:agentforge123@postgres:5432/agent_forge` |
| `REDIS_URL` | Redis connection string (optional) | `redis://localhost:6379/0` |
| `SECRET_KEY` | JWT signing secret | **Generate new one!** |
| `JWT_EXPIRE_MINUTES` | JWT expiration time | `10080` |
| `OPENAI_API_KEY` | OpenAI API key | Required for OpenAI |
| `ANTHROPIC_API_KEY` | Anthropic API key | Required for Claude |
| `AWS_ACCESS_KEY_ID` | AWS access key | Required for Bedrock |
| `AWS_SECRET_ACCESS_KEY` | AWS secret key | Required for Bedrock |
| `AWS_REGION` | AWS region | `us-east-1` |
| `FOUNDRY_API_KEY` | Foundry API key | Required for Foundry |
| `FOUNDRY_BASE_URL` | Foundry base URL | Required for Foundry |
| `DEFAULT_PROVIDER` | Default AI provider | `openai` |
| `DEFAULT_MODEL` | Default model | `gpt-4o-mini` |
| `DEBUG` | Debug mode | `False` |
| `LOG_LEVEL` | Logging level | `INFO` |

## Project Structure

```
agent-forge/
├── agent_forge/
│   ├── __init__.py
│   ├── main.py              # FastAPI app
│   ├── api/                 # API routes
│   ├── core/                 # Config, logging, security
│   ├── models/               # Database models
│   ├── providers/            # AI provider adapters
│   └── agents/              # LangChain agents
├── tests/                  # Test suite
├── alembic/               # Database migrations
├── logs/                  # Log files
├── pyproject.toml          # Poetry dependencies
├── Dockerfile             # Docker build
├── docker-compose.yml      # Docker Compose
├── env.example            # Environment template
└── README.md             # This file
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/agents` | Create new agent |
| GET | `/api/v1/agents` | List all agents |
| GET | `/api/v1/agents/{id}` | Get agent by ID |
| PUT | `/api/v1/agents/{id}` | Update agent |
| DELETE | `/api/v1/agents/{id}` | Delete agent |
| POST | `/api/v1/agents/{id}/chat` | Chat with agent |
| GET | `/api/v1/configs` | List agent configs |

## Links

- Website: https://permalator.com/
- Docs: https://permalator.gitbook.io/documentation/
- X: https://x.com/permalator
- GitHub: https://github.com/permalator

## License

MIT License - see [LICENSE](LICENSE) for details.
