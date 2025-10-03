from langchain.llms.base import LLM
from typing import Optional, List, Any
from groq import Groq
import os
from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_react_agent
from langchain.prompts import PromptTemplate
from langchain.tools import Tool
from langchain.chains import RetrievalQA
from embeddings import create_vectorstore
from typing import Dict
import json
from langchain.output_parsers import StructuredOutputParser, ResponseSchema
import concurrent.futures
import re
try:
    from dateutil.parser import parse as _dateparse
except Exception:
    _dateparse = None

# Load environment variables from .env file
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in environment variables")

client = Groq(api_key=GROQ_API_KEY)

class GroqLLM(LLM):
    model_name: str = GROQ_MODEL
    
    def __init__(self, model_name: str = GROQ_MODEL):
        super().__init__()
        self.model_name = model_name

    @property
    def _llm_type(self) -> str:
        return "groq"

    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        try:
            response = client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                stop=stop
            )
            return response.choices[0].message.content
        except Exception as e:
            msg = str(e)
            if "decommissioned" in msg or "model_decommissioned" in msg:
                raise RuntimeError(
                    f"Model '{self.model_name}' is not available. Set a supported model via the GROQ_MODEL env var and restart."
                ) from e
            raise

    def _generate(
        self,
        prompts: List[str],
        stop: Optional[List[str]] = None,
        **kwargs: Any
    ) -> Any:
        from langchain.schema import Generation, LLMResult
        
        generations = []
        for prompt in prompts:
            response = client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                stop=stop
            )
            text = response.choices[0].message.content
            generations.append([Generation(text=text)])
        
        return LLMResult(generations=generations)


def get_legal_tools():
    def search_legal_documents(query: str) -> str:
        return f"Searching for: {query}"
    
    tools = [
        Tool(
            name="SearchLegalDocuments",
            func=search_legal_documents,
            description="Useful for searching through legal documents"
        )
    ]
    return tools


def get_models(models_to_use: Optional[List[str]] = None) -> Dict[str, LLM]:
    models: Dict[str, LLM] = {}

    if models_to_use:
        entries = models_to_use
    else:
        env_models = os.getenv("GROQ_MODELS")
        if env_models:
            entries = [m.strip() for m in env_models.split(",") if m.strip()]
        else:
            entries = [GROQ_MODEL] if GROQ_MODEL else []

    for entry in entries:
        if entry.startswith("groq:"):
            mn = entry.split(":", 1)[1]
            key = f"groq:{mn}"
        else:
            mn = entry
            key = f"groq:{mn}"
        if mn:
            models[key] = GroqLLM(model_name=mn)

    return models


def extract_dates_from_text(text: str, max_results: int = 10):
    patterns = [
        r"\b\d{4}-\d{2}-\d{2}\b",
        r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",
        r"\b\d{1,2}-\d{1,2}-\d{2,4}\b",
        r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}\b",
        r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b",
    ]
    regex = re.compile("|".join(f"({p})" for p in patterns), flags=re.IGNORECASE)
    found = []
    for m in regex.finditer(text):
        raw = m.group(0)
        start, end = max(0, m.start()-40), min(len(text), m.end()+40)
        context = text[start:end].strip().replace("\n", " ")
        iso = None
        if _dateparse:
            try:
                dt = _dateparse(raw, dayfirst=True, fuzzy=True)
                iso = dt.date().isoformat()
            except Exception:
                iso = None
        found.append({"date": iso or raw, "context": context})
        if len(found) >= max_results:
            break
    return found


def run_agent(query: str, text: Optional[str] = None, tools: Optional[List] = None, 
              model_name: Optional[str] = None, models_list: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Comprehensive Indian legal document analyzer with enhanced prompt engineering
    """
    if not text or text.strip() == "":
        return {"error": "No document text provided. Upload a file first."}

    try:
        vectorstore = create_vectorstore(text)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 8})  # Increased for better context
    except Exception as e:
        return {"error": f"Error creating vectorstore: {e}"}

    try:
        docs = retriever.get_relevant_documents(query)
        context_text = "\n\n---\n\n".join(d.page_content for d in docs)
    except Exception as e:
        return {"error": f"Error retrieving documents: {e}"}

    # Enhanced response schema covering all critical aspects
    response_schemas = [
        ResponseSchema(
            name="document_type",
            description="Type of legal document (e.g., Contract, Agreement, Deed, Notice, Petition, MOU, Court Order, etc.)"
        ),
        ResponseSchema(
            name="parties_involved",
            description="List of objects with 'party_name', 'role' (e.g., Plaintiff, Defendant, First Party, Lessor), 'address', and 'identification' (PAN, CIN, Aadhaar ref if mentioned)"
        ),
        ResponseSchema(
            name="important_dates",
            description="List of objects with 'date' (YYYY-MM-DD format), 'type' (e.g., Execution Date, Effective Date, Expiry Date, Limitation Period, Filing Date), and 'context'"
        ),
        ResponseSchema(
            name="monetary_terms",
            description="List of objects with 'amount', 'currency' (INR unless specified), 'purpose' (e.g., Consideration, Penalty, Security Deposit, Compensation), and 'payment_terms'"
        ),
        ResponseSchema(
            name="relevant_statutes",
            description="List of objects with 'statute_name', 'section_number', 'citation', 'relevance_summary', and 'compliance_requirement'"
        ),
        ResponseSchema(
            name="jurisdiction_and_venue",
            description="Object with 'jurisdiction' (State/Union Territory in India), 'court_venue', 'governing_law', and 'arbitration_clause' if present"
        ),
        ResponseSchema(
            name="obligations_and_covenants",
            description="List of key obligations, duties, representations, warranties, and covenants with responsible party and deadline if applicable"
        ),
        ResponseSchema(
            name="rights_and_remedies",
            description="List of rights granted and remedies available, including termination rights, indemnification, and dispute resolution mechanisms"
        ),
        ResponseSchema(
            name="conditions_precedent",
            description="List of conditions that must be satisfied before agreement becomes effective or obligations arise"
        ),
        ResponseSchema(
            name="termination_clauses",
            description="Details on termination conditions, notice periods, consequences of termination, and survival clauses"
        ),
        ResponseSchema(
            name="compliance_requirements",
            description="List of regulatory compliances required (GST, Stamp Duty, Registration, ROC filings, etc.) with specific Indian legal requirements"
        ),
        ResponseSchema(
            name="indemnity_and_liability",
            description="Indemnification provisions, liability caps, limitations, and insurance requirements"
        ),
        ResponseSchema(
            name="confidentiality_and_ip",
            description="Confidentiality obligations, intellectual property rights, data protection (IT Act compliance), and non-compete clauses"
        ),
        ResponseSchema(
            name="risk_analysis",
            description="List of potential legal risks, ambiguities, missing clauses, unfavorable terms, or compliance gaps identified"
        ),
        ResponseSchema(
            name="stamp_duty_and_registration",
            description="Analysis of stamp duty requirements based on document type and jurisdiction, registration requirements under Indian Registration Act"
        ),
        ResponseSchema(
            name="limitation_periods",
            description="Applicable limitation periods under Indian Limitation Act, 1963 with specific articles if identifiable"
        ),
        ResponseSchema(
            name="overall_summary",
            description="Comprehensive 5-7 sentence summary covering nature, purpose, key terms, obligations, and critical observations"
        ),
        ResponseSchema(
            name="recommendations",
            description="List of actionable recommendations for improving document, addressing risks, or ensuring compliance"
        )
    ]
    
    parser = StructuredOutputParser.from_response_schemas(response_schemas)
    format_instructions = parser.get_format_instructions()

    # Comprehensive Indian legal analysis prompt
    instruction_template = f"""
You are an expert legal analyst specializing in Indian law with deep knowledge of:
- Indian Contract Act, 1872
- Indian Partnership Act, 1932
- Companies Act, 2013 and 1956
- Transfer of Property Act, 1882
- Indian Registration Act, 1908
- Indian Stamp Act, 1899 and State Stamp Acts
- Limitation Act, 1963
- Arbitration and Conciliation Act, 1996
- Consumer Protection Act, 2019
- Information Technology Act, 2000
- Real Estate (Regulation and Development) Act, 2016
- Indian Evidence Act, 1872
- Code of Civil Procedure, 1908
- Negotiable Instruments Act, 1881
- GST and tax laws
- Employment and labor laws

TASK: Analyze the following legal document comprehensively. You must address ALL aspects below:

1. DOCUMENT IDENTIFICATION
   - Classify document type precisely
   - Identify all parties with their complete details (names, addresses, registration numbers)

2. CRITICAL DATES ANALYSIS
   - Extract ALL dates: execution, effective, expiry, renewal, payment deadlines, notice periods
   - Calculate limitation periods under Limitation Act
   - Flag time-sensitive obligations

3. FINANCIAL TERMS
   - Identify all monetary amounts with context
   - Note currency, payment terms, penalties, liquidated damages
   - Check for consideration adequacy (Contract Act requirement)

4. STATUTORY COMPLIANCE
   - Identify ALL applicable Indian statutes with specific sections
   - Note registration requirements under Indian Registration Act
   - Calculate stamp duty obligations (state-specific if jurisdiction identified)
   - Flag mandatory compliances (GST, TDS, ROC filings, etc.)

5. JURISDICTION & DISPUTE RESOLUTION
   - Identify governing law and jurisdiction (which Indian state/courts)
   - Note arbitration clauses (Arbitration Act compliance)
   - Check for proper venue selection

6. OBLIGATIONS & PERFORMANCE
   - List all obligations of each party with timelines
   - Identify conditions precedent and subsequent
   - Note representations, warranties, and covenants

7. RIGHTS & REMEDIES
   - Catalog rights granted to each party
   - Identify remedies available (specific performance, damages, injunction)
   - Note indemnification and limitation of liability clauses

8. TERMINATION & SURVIVAL
   - Detail termination conditions and procedures
   - Note notice requirements
   - Identify surviving clauses post-termination

9. SPECIAL PROVISIONS
   - Confidentiality and non-disclosure terms
   - Intellectual property rights and licenses
   - Non-compete and non-solicitation (enforceability under Indian law)
   - Force majeure clauses
   - Data protection (IT Act/upcoming Digital Personal Data Protection Act)

10. RISK ASSESSMENT
    - Identify unfavorable or one-sided terms
    - Flag ambiguous language or missing definitions
    - Note missing standard clauses (entire agreement, severability, amendment procedure)
    - Highlight potential enforceability issues under Indian law
    - Check for contradictions or inconsistencies

11. STAMP DUTY & REGISTRATION ANALYSIS
    - Determine stamp duty payable based on document nature
    - State whether compulsory registration required (Section 17, Registration Act)
    - Note consequences of non-compliance (Section 35, Stamp Act)

12. LIMITATION PERIOD
    - Apply Limitation Act provisions
    - Identify starting point of limitation
    - Note any acknowledgment of debt or extension clauses

13. RECOMMENDATIONS
    - Suggest improvements to protect client interests
    - Recommend additional clauses for completeness
    - Advise on compliance steps needed
    - Flag urgent actions required

Return output in EXACTLY the format specified below. Be thorough, precise, and India-specific.

FORMAT INSTRUCTIONS:
{format_instructions}

DOCUMENT CONTEXT (extracted relevant passages):
{context_text}

ANALYSIS QUERY: {query}

IMPORTANT GUIDELINES:
- Use Indian legal terminology and concepts
- Cite specific sections of Indian statutes where applicable
- Consider state-specific variations (especially for stamp duty, registration)
- Flag both explicit terms and implied obligations under Indian law
- Be practical: identify not just what the document says, but what it should say
- For dates, always use YYYY-MM-DD format (ISO 8601)
- For amounts, specify INR unless document states otherwise
- If information is not present in the document, state "Not specified" rather than inventing
"""

    results: Dict[str, Any] = {}

    if model_name:
        if model_name.startswith("groq"):
            mn = model_name.split(":", 1)[-1]
            llm_inst = GroqLLM(model_name=mn)
            models = {model_name: llm_inst}
        else:
            models = get_models([model_name])
    else:
        models = get_models(models_list)

    if not models:
        return {"error": "No Groq models configured. Set GROQ_MODEL in .env or pass models_list."}

    def call_and_parse(name: str, llm_inst: LLM):
        try:
            raw = llm_inst(instruction_template)
        except Exception as e:
            return name, {"error": f"Error calling model: {e}"}

        try:
            parsed = parser.parse(raw)
            if parsed and isinstance(parsed, dict):
                imp_dates = parsed.get("important_dates") or []
                if not imp_dates:
                    fallback = extract_dates_from_text(context_text)
                    if fallback:
                        parsed["important_dates"] = fallback
            return name, {"model": name, "result": parsed}
        except Exception:
            fallback = extract_dates_from_text(context_text)
            return name, {
                "model": name, 
                "result_raw": raw, 
                "note": "Parser failed — inspect result_raw for unstructured analysis.", 
                "fallback_dates": fallback
            }

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(models))) as ex:
        futures = {ex.submit(call_and_parse, n, l): n for n, l in models.items()}
        for fut in concurrent.futures.as_completed(futures):
            name, res = fut.result()
            results[name] = res

    return results


if __name__ == "__main__":
    test_query = "Analyze this legal document comprehensively"
    sample_text = """
    LEASE AGREEMENT
    
    This Lease Agreement dated 15th March 2024 between:
    Ram Kumar, residing at 123 MG Road, Bangalore - 560001 (Lessor)
    AND
    Tech Solutions Pvt Ltd, CIN: U72900KA2020PTC135789 (Lessee)
    
    Monthly rent: Rs. 50,000/-
    Security deposit: Rs. 3,00,000/-
    Lease period: 3 years from 1st April 2024
    Subject to jurisdiction of courts in Bangalore.
    """
    response = run_agent(test_query, text=sample_text)
    print(json.dumps(response, indent=2))