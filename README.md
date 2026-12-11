# Product Support Agents - AI Customer Support Automation

A multi-agent system that drafts replies to customer support emails with LangGraph and RAG, sends the safe ones, and holds the rest for a person to approve, edit, rewrite or take over.

## Overview

Each email is classified, answered from product documentation or the customer's account record, and checked by a QA agent. A review policy then decides whether the reply can go out on its own. Replies that quote account data, touch sensitive topics (legal threats, security, refunds, data deletion), come from an upset customer, or did not clearly pass QA pause the LangGraph run until a reviewer decides, in a terminal (`review.py`) or a small web console (`review_app.py`). Paused runs are stored in SQLite, so nothing is lost when the process restarts.

## Key Features

### Core Capabilities
- **Intelligent Email Classification** - Categorizes emails into technical support, billing, product inquiries, feature requests, and feedback with priority assignment
- **RAG-Powered Responses** - Retrieves accurate information from product documentation using hybrid semantic + keyword search
- **Customer Database Integration** - Queries SQLite database for real-time billing and account information
- **Multi-Agent Workflow** - Four specialized agents (Classifier, Response, Database, QA) orchestrated via LangGraph
- **Advanced Safety Checks** - PII detection (Presidio), toxic language filtering, and content validation
- **Quality Assurance** - Built-in review system with automatic revision loop for improved responses
- **Human Approval Loop** - Risky drafts pause for a person (approve, edit, ask for a rewrite, or take over), with an audit log of every decision
- **Email Threading** - Replies properly threaded in Gmail conversations

### Advanced RAG Features
- **Multi-Query Retrieval** - Generates query variations for improved recall (+10-15% accuracy)
- **Reciprocal Rank Fusion (RRF)** - Combines results from multiple retrieval strategies
- **Contextual Compression** - Extracts only relevant sentences from retrieved documents
- **Query Decomposition** - Breaks complex queries into simpler sub-queries
- **Hybrid Search** - Combines semantic and keyword (BM25) search
- **Cross-Encoder Reranking** - Reorders results for maximum relevance

### Database Integration
- **SQLite Database** - Built-in, zero-setup database for customer data (perfect for development and Google Colab)
- **Automatic Database Check** - System detects billing/membership queries and checks database first
- **Read-Only Security** - Only SELECT queries permitted, all parameterized to prevent SQL injection
- **Detailed Logging** - All database operations logged with customer info
- **Redis Caching** - Optional sub-millisecond response times with Redis
- **Personalized Responses** - Answers billing queries with actual customer data (subscription, payment history, usage)
- **Automatic Fallback** - Uses documentation when database info unavailable

## Architecture

### Agent Structure

| Agent | Purpose | Capabilities |
|-------|---------|--------------|
| **Classifier** | Email categorization | Categorizes emails, assigns priority, determines routing |
| **Response Agent** | RAG + generation | Document retrieval with optional advanced features, response generation |
| **Database Agent** | Customer data queries | Retrieves customer billing/subscription data from SQLite |
| **QA Agent** | Safety & quality validation | PII detection, toxic language check, tone analysis, quality scoring |

### LangGraph Workflow

```
Email → Classify ─┬─ feedback / feature request → log it
                  ├─ unrelated → skip
                  └─ Retrieve (account record if sender is authenticated, else docs)
                        ↓
                     Draft reply ←──────────────┐ (QA revision, or reviewer asks for a rewrite)
                        ↓                       │
                     QA check ──────────────────┤
                        ↓                       │
                     Review gate ── needs a person? ── Human review (interrupt) ─┬─ approve / edit → Send
                        │ no                                                     ├─ rewrite ──────┘
                        ↓                                                        └─ take over → no reply
                     Send (at most once, via the sent-replies ledger)
```

## Human Review

The review gate (`workflows/review_policy.py`) holds a reply for a person when any of these apply:

| Reason | Why |
|---|---|
| QA did not approve, or a safety check blocked it | Never sent unreviewed, in any mode |
| QA score below 9.0 (QA approves at 8.0) | Borderline drafts get a look |
| Reply quotes the customer's account record | Wrong numbers here are costly |
| Customer mentions legal action, a security concern, a refund/dispute/cancellation, or a data deletion request | Sensitive topics are judged from the customer's own words, so a misclassification cannot hide them |
| Customer sent an SSN or card number, or the email asks for passwords/card numbers | Possible data leak or phishing |
| Customer is upset (shouting, or several angry words) | Tone matters more than speed |
| High priority, unsure classification, redacted draft, no source found, or the reply hands over to a team | Someone has to own the follow-up |

`--approval-mode all` holds every reply (useful while the system is new); `none` holds only
replies QA did not approve. The default is `risky`, the table above.

When a reply is held, the run pauses with LangGraph's `interrupt()` and its state is saved in
`cache/checkpoints.sqlite3`. The email stays unread and is labelled `AWAITING_APPROVAL` in Gmail.
A reviewer can then:

- **approve** - send the draft as it is
- **edit** - send their own text instead
- **rewrite** - give the model instructions; the new draft goes through QA and comes back for review
- **take over** (`escalate`) - send nothing; the email is labelled `NEEDS_REVIEW` for a person to answer

```bash
python review.py                 # walk through the queue
python review.py list            # what is waiting, and why
python review.py stats           # approved-unchanged rate, edits, rewrites, time to decision
streamlit run review_app.py      # the same in a browser (localhost only)
```

Decisions resume the paused run from where it stopped. Each decision is recorded with the
reviewer's name, the draft they saw and the text that was sent (`cache/reviews.sqlite3`). If two
reviewers act on the same reply, only the first decision applies. A low approved-unchanged rate
shows which categories or prompts need work.

## Technology Stack

- **LangGraph** - Multi-agent workflow orchestration
- **LangChain** - AI framework and RAG implementation
- **Groq API** - Fast cloud-based LLM inference (14.4k free requests/day)
- **Instructor + Pydantic** - Structured, validated LLM outputs
- **Sentence Transformers** - Local embeddings and cross-encoder reranking
- **ChromaDB** - Vector database for document storage
- **Presidio** - PII detection and anonymization
- **SQLite** - Built-in database for customer data
- **Redis** - Optional caching layer
- **Gmail API** - Email operations and threading
- **Python 3.9+** - Core runtime

## Installation

### Prerequisites

- Python 3.9 or higher
- 4GB RAM minimum (8GB recommended)
- Groq API key (free at https://console.groq.com)

### Setup Steps

1. **Clone Repository**
```bash
git clone <repository-url>
cd ProductSupportAgents
```

2. **Install Dependencies**
```bash
pip install -r requirements.txt
```

3. **Configure Environment**

Create `.env` file:
```bash
# Required
GROQ_API_KEY=your_groq_api_key_here

# Optional
GROQ_MODEL=llama-3.1-8b-instant  # Default model
GMAIL_EMAIL=support@yourcompany.com

# Optional Redis (for caching)
REDIS_HOST=localhost
REDIS_PORT=6379
```

4. **Initialize Vector Store**
```bash
python setup_vectorstore.py
```

5. **Test the System**
```bash
python main.py
```

## Quick Start

### Process the sample emails (no Gmail needed)
```bash
python main.py --mock-emails
python review.py --mock          # review the replies that were held
```

### Run the tests
```bash
pip install -r requirements-test.txt
pytest
```

### Run with Real Gmail
```bash
python main.py                       # process the inbox once
python main.py --mode continuous     # keep watching it
python main.py --approval-mode all   # hold every reply for review
```

## Configuration

### Enable Advanced RAG Features

In `workflows/support_workflow.py`:

```python
from agents.response_agent import ResponseAgent

self.response_agent = ResponseAgent(
    use_reranking=True,              # Standard (enabled by default)
    use_query_enhancement=True,      # Standard (enabled by default)
    use_hybrid_search=True,          # Standard (enabled by default)
    use_multi_query=True,            # Advanced (+10-15% accuracy, optional)
    use_query_decomposition=True,    # Advanced (for complex queries, optional)
    use_contextual_compression=True  # Advanced (reduces noise, optional)
)
```

**Performance Impact:**
- Standard features: ~2s per email
- With advanced features: ~3-4s per email, +30-40% accuracy

### Database Configuration

The SQLite database is created automatically with sample data on first run:
- Database file: `customer_data.db`
- Sample customer: `john.doe@example.com`
- Includes: subscription, payment history, usage data, invoices

To add your own customer data, edit `database/schema_sqlite.sql` (schema and sample rows).

### Available Groq Models

- **llama-3.1-8b-instant** (Default) - Fast, balanced performance (500+ tok/s)
- **llama-3.3-70b-versatile** - Higher quality (300+ tok/s)
- **mixtral-8x7b-32768** - Excellent balance (400+ tok/s)

Change model in `.env`: `GROQ_MODEL=model_name`

## Gmail Integration

### Setup

1. Enable Gmail API in [Google Cloud Console](https://console.cloud.google.com/apis/credentials)
2. Create OAuth 2.0 credentials (Desktop app type)
3. Download `credentials.json` to project root
4. Run system - first run will prompt for authentication
5. Token saved to `token.pickle` for future use

### Features

- Proper email threading in conversations
- Automatic labeling for manual review
- Read/unread status management
- Error handling with troubleshooting guidance

## Project Structure

```
ProductSupportAgents/
├── agents/
│   ├── classifier.py         # Email classification
│   ├── response_agent.py     # RAG + response generation (with advanced features)
│   ├── database_agent.py     # SQLite customer queries
│   └── qa_agent.py          # Safety & quality validation
├── workflows/
│   ├── support_workflow.py   # LangGraph orchestration (pauses for human review)
│   ├── review_policy.py      # Which replies need a person, and why
│   ├── review_service.py     # Approve / edit / rewrite / take over
│   └── runtime.py            # Wires mailbox, ledger, checkpoints and review queue
├── utils/
│   ├── vector_store.py       # ChromaDB management
│   ├── groq_loader.py        # Groq API loader
│   ├── instructor_llm.py     # Structured outputs
│   ├── email_handler.py      # Gmail API operations
│   ├── sender_auth.py        # Checks SPF/DKIM/DMARC results for the From address
│   ├── sent_ledger.py        # Makes sure each email gets at most one reply
│   └── review_store.py       # Review queue and decision audit log
├── data/
│   ├── product_docs/         # Product documentation (markdown)
│   └── test_emails/          # Test email JSON files
├── database/
│   └── schema_sqlite.sql     # SQLite schema + sample data
├── customer_data.db          # SQLite database (auto-created)
├── main.py                   # Main execution script
├── review.py                 # Review held replies in the terminal
├── review_app.py             # Review console (Streamlit, localhost)
├── setup_vectorstore.py      # Vector store initialization
├── tests/                    # Offline tests (no LLM, Gmail or vector store needed)
├── requirements.txt          # Python dependencies
└── requirements-test.txt     # Minimal dependencies for the tests
```

## Usage

### Supported Email Categories

| Category | Database Check | Response Source |
|----------|---------------|-----------------|
| **Technical Support** | No | Product documentation |
| **Product Inquiry** | No | Product documentation |
| **Billing** | Yes | Customer database + documentation |
| **Feature Request** | No | Acknowledgment only |
| **Feedback** | No | Acknowledgment only |

### Response Examples

**Without Database (Technical Query):**
> "How do I integrate with Slack?"
>
> Response uses product documentation to provide step-by-step integration instructions.

**With Database (Billing Query):**
> "Why was I charged $49.99?" (from john.doe@example.com)
>
> System logs:
> ```
> [Workflow] Category 'billing' requires database check
> [Database] Checking database for customer: john.doe@example.com
> [Database] Found customer: John Doe
> [Database]   Plan: Pro Plan ($49.99/monthly)
> [Workflow] Using database context for response
> ```
>
> Response: "You were charged $49.99 on [date] for your monthly Pro Plan subscription. This is your regular billing. Your next charge of $49.99 will be on [date]. You're currently using 8/10 projects and 45/100 GB storage."

### Quality Assurance

Responses are scored 0-10. QA approves a draft at 8.0 or above with no issues; below that the
draft is revised (up to `--max-revisions`) and then held for a person. With the default approval
mode, only drafts scoring 9.0 or above that raise none of the review reasons are sent on their own.

## Performance

### Response Times

| Configuration | Time per Email | Use Case |
|--------------|----------------|----------|
| Standard RAG | ~2s | General queries |
| Advanced RAG | ~3-4s | Complex queries, higher accuracy |
| Database query | ~2s | Billing/account queries |
| With Redis cache | <1s | Repeated queries |

### Optimizations

- Groq API: 300-500 tokens/second inference
- Parallel document retrieval
- Hybrid semantic + keyword search
- Cross-encoder reranking
- Optional Redis caching
- Efficient embedding models

## Google Colab Support

The system works perfectly in Google Colab with zero configuration:

1. SQLite database auto-creates on first run
2. All dependencies install via pip
3. Optional: Use Upstash Redis (free cloud Redis) for caching

See test files for examples of running in Colab.

## Customization

### Add Product Documentation

1. Place markdown files in `data/product_docs/`
2. Rebuild vector store: `python setup_vectorstore.py`

### Modify Response Templates

Edit category-specific prompts in `agents/response_agent.py`

### Add Customer Data

```python
import sqlite3

conn = sqlite3.connect('customer_data.db')
cursor = conn.cursor()

# Add customer, subscription, payment data
# See database/schema_sqlite.sql for the tables

conn.commit()
conn.close()
```

### Adjust Quality Thresholds

Modify QA agent approval logic in `agents/qa_agent.py`

## Testing

### Run the test suite
```bash
pip install -r requirements-test.txt
pytest
```

The tests run the real LangGraph workflow and QA agent with stubbed models, so they need no
API keys and run in about a second. They cover:
- Revision loop (rewrites get QA feedback; the loop ends in manual review instead of a recursion error)
- Replies built from account data are never cached or served to another sender
- Account data is only looked up for authenticated senders
- QA rejects low scores and fails closed when the QA model is unavailable
- Each email gets at most one reply, even across restarts
- Prompts never promise a follow-up timeframe
- Human review: the run pauses, survives a restart, and resumes on approve / edit / rewrite /
  take over; a second decision on the same reply is refused; the review policy flags the
  sensitive sample emails and leaves ordinary ones alone

CI runs them on every push and pull request (`.github/workflows/tests.yml`).

### Test with Sample Emails
```bash
python main.py
# Select option 2: Process test email
# Choose billing test email to see database check in action
```

### Test Individual Components
```python
from agents.classifier import EmailClassifierAgent
from agents.response_agent import ResponseAgent
from agents.database_agent import get_database_agent

# Test classification
classifier = EmailClassifierAgent()

# Test database
db = get_database_agent()
account = db.get_customer_by_email("john.doe@example.com")
```

## Production Deployment

### Scaling Considerations

- Run on dedicated server with 16GB+ RAM
- Use Groq API for consistent performance
- Implement Redis for distributed caching
- Add monitoring and alerting
- Set up log aggregation
- Consider cloud vector database for multi-instance deployments

### Security

**Data Privacy:**
- Email content sent to Groq API - review their privacy policy
- SQLite database stored locally
- PII automatically detected and can be redacted
- Store API keys in environment variables

**Best Practices:**
- Rotate Gmail API tokens periodically
- Monitor response quality scores
- Keep product documentation updated
- Review feedback logs regularly
- Implement rate limiting for API calls

## Troubleshooting

### Model Loading Issues
- Verify `GROQ_API_KEY` is set correctly
- Check internet connection for API access

### Database Issues
- Database auto-creates on first run
- Check if `customer_data.db` file exists

### Vector Store Errors
- Reinitialize: `python setup_vectorstore.py`
- Check `data/product_docs/` has markdown files

### Gmail Authentication Issues
- Use Desktop app client ID for Colab
- Add your email as test user in Google Cloud Console
- Delete `token.pickle` and re-authenticate

### Performance Issues
- Use smaller Groq model (llama-3.1-8b-instant)
- Disable advanced RAG features
- Enable Redis caching

## System Requirements

**Minimum:**
- CPU: Any modern processor
- RAM: 4GB
- Storage: 2GB free

**Recommended:**
- CPU: 4+ cores
- RAM: 8GB
- Storage: 5GB free (SSD preferred)

## Limitations

- English language only (extensible to other languages)
- Synchronous processing (one email at a time)
- Local vector store (can be upgraded to cloud services)

## Future Enhancements

- Multi-language support
- Parallel email processing
- Cloud vector database integration
- Advanced analytics and reporting
- CRM system integration
- Sentiment analysis

## Safeguards

- **Account data needs an authenticated sender.** Gmail's SPF/DKIM/DMARC result for the From
  domain must pass before the sender's account is looked up; otherwise the reply asks them to
  write from their account address.
- **Personal replies are never cached.** Only documentation-based replies go into the response cache.
- **QA fails closed.** A reply needs a QA score of at least 8/10 and no issues; if the QA model
  errors, the email goes to manual review instead of being sent.
- **At most one reply per email.** A SQLite ledger (`cache/sent_replies.sqlite3`) records each
  reply. An interrupted send is never retried automatically; it is labelled `NEEDS_REVIEW`.
- **No promised timeframes.** Escalations say the team has the request, without a deadline.
- **Risky replies wait for a person.** See [Human Review](#human-review). The review console
  listens on localhost only; anyone who can open it can send email as the support address.

## License

MIT License - see [LICENSE](LICENSE)

## Acknowledgments

Built with:
- [LangChain](https://github.com/langchain-ai/langchain) - AI application framework
- [LangGraph](https://github.com/langchain-ai/langgraph) - Agent orchestration
- [HuggingFace](https://huggingface.co) - Embeddings and models
- [ChromaDB](https://www.trychroma.com) - Vector database
- [Groq](https://groq.com) - Fast LLM inference API
- [Presidio](https://microsoft.github.io/presidio/) - PII detection

## Support

For issues or questions:
- Check troubleshooting section above
- Review error messages carefully
- Verify configuration is correct
- Ensure all prerequisites are met
