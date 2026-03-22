"""
LLM Provider — TinyLlama loaded directly via HuggingFace Transformers.
No Ollama needed. Runs 100% locally on CPU.
Optimized for 6GB RAM — reduced tokens, faster generation.
"""

import time
import torch
from typing import Optional
from config.settings import settings
from utils.logger import get_logger

logger = get_logger("llm_provider")


class LLMProvider:
    """
    Manages TinyLlama loaded directly from HuggingFace.
    Optimized for 6GB RAM CPU machines.
    """

    def __init__(self):
        self._llm = None
        self._tokenizer = None
        self._model = None
        self._pipe = None
        self._model_name: str = settings.llm.model_name
        self._is_loaded: bool = False
        self._max_new_tokens: int = min(settings.llm.max_tokens, 200)  # Cap at 200 for speed
        logger.info(f"LLMProvider initialized (model: {self._model_name})")

    def _load_model(self):
        """Load TinyLlama model and tokenizer. Lazy loaded on first use."""
        if self._is_loaded:
            return

        logger.info(f"Loading model: {self._model_name} (this may take 1-2 minutes first time)...")
        start = time.time()

        from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

        # Load tokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(
            self._model_name,
            trust_remote_code=True,
        )

        # Set pad token if missing
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        # Load model — optimized for low RAM
        self._model = AutoModelForCausalLM.from_pretrained(
            self._model_name,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            device_map="cpu",
        )

        # Create text generation pipeline — NO max_length, only max_new_tokens
        self._pipe = pipeline(
            "text-generation",
            model=self._model,
            tokenizer=self._tokenizer,
            do_sample=True,
            temperature=settings.llm.temperature,
            top_p=0.9,
            repetition_penalty=1.15,
            pad_token_id=self._tokenizer.eos_token_id,
        )

        elapsed = time.time() - start
        self._is_loaded = True
        logger.info(f"Model loaded in {elapsed:.1f}s")

    def _format_chat_prompt(self, user_message: str, system_message: str = None) -> str:
        """
        Format prompt using TinyLlama's chat template (ChatML format).
        Keep prompts SHORT to get faster responses.
        """
        if system_message is None:
            system_message = "You are a helpful banking assistant. Be concise."

        # Keep system message short
        system_message = system_message[:300]

        prompt = (
            f"<|system|>\n{system_message}</s>\n"
            f"<|user|>\n{user_message}</s>\n"
            f"<|assistant|>\n"
        )
        return prompt

    def _extract_response(self, full_output: str, prompt: str) -> str:
        """Extract only the assistant's response from full output."""
        if "<|assistant|>" in full_output:
            response = full_output.split("<|assistant|>")[-1]
        elif prompt in full_output:
            response = full_output[len(prompt):]
        else:
            response = full_output

        # Clean up special tokens
        for token in ["</s>", "<|user|>", "<|system|>", "<|assistant|>", "<|end|>"]:
            response = response.replace(token, "")

        return response.strip()

    def test_connection(self) -> bool:
        """Test if model loads and generates text."""
        try:
            logger.info("Testing LLM connection...")
            start = time.time()
            response = self.invoke("Say hello in one sentence.")
            elapsed = time.time() - start

            if response and len(response.strip()) > 0:
                logger.info(
                    f"LLM working! Model: {self._model_name} | "
                    f"Response time: {elapsed:.1f}s | "
                    f"Response: {response.strip()[:80]}"
                )
                return True
            else:
                logger.warning("LLM returned empty response")
                return False

        except Exception as e:
            logger.error(f"LLM test failed: {e}")
            return False

    def invoke(self, prompt: str, system_message: str = None) -> str:
        """
        Send a prompt to TinyLlama and get response.

        Args:
            prompt: User message / question
            system_message: Optional system prompt override

        Returns:
            Generated response string
        """
        try:
            self._load_model()

            # Truncate prompt to avoid slow generation
            prompt = prompt[:800]

            # Format as chat
            formatted = self._format_chat_prompt(prompt, system_message)

            logger.info(f"Generating response (max {self._max_new_tokens} tokens)...")
            start = time.time()

            # Generate — ONLY use max_new_tokens, NOT max_length
            outputs = self._pipe(
                formatted,
                max_new_tokens=self._max_new_tokens,
                do_sample=True,
                temperature=settings.llm.temperature,
                top_p=0.9,
                repetition_penalty=1.15,
            )

            elapsed = time.time() - start
            logger.info(f"Generation completed in {elapsed:.1f}s")

            full_output = outputs[0]["generated_text"]
            response = self._extract_response(full_output, formatted)

            # If response is empty, return a fallback
            if not response or len(response.strip()) < 5:
                logger.warning("LLM returned empty/short response, using fallback")
                return "I can help you with that. Could you please provide more details about your request?"

            return response

        except Exception as e:
            logger.error(f"LLM invoke failed: {e}")
            return "I'm sorry, I'm having trouble processing your request right now. Please try again."

    def invoke_with_prompt_template(
        self,
        template: str,
        variables: dict,
        system_message: str = None
    ) -> str:
        """
        Fill a prompt template with variables and invoke LLM.
        """
        try:
            from langchain_core.prompts import PromptTemplate

            prompt = PromptTemplate(
                template=template,
                input_variables=list(variables.keys())
            )
            formatted = prompt.format(**variables)

            # Truncate to keep generation fast
            formatted = formatted[:800]

            return self.invoke(formatted, system_message=system_message)

        except Exception as e:
            logger.error(f"Prompt template invocation failed: {e}")
            return f"Error processing request: {str(e)}"

    def create_chain(self, prompt_template):
        """
        Create a LangChain runnable chain.
        """
        from langchain_core.output_parsers import StrOutputParser
        chain = prompt_template | self.llm | StrOutputParser()
        return chain

    @property
    def llm(self):
        """Get LangChain-compatible LLM."""
        if self._llm is None:
            self._load_model()
            from langchain_huggingface import HuggingFacePipeline
            self._llm = HuggingFacePipeline(pipeline=self._pipe)
        return self._llm

    def get_langchain_llm(self):
        """Return LangChain LLM object for use in LangGraph."""
        return self.llm

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @property
    def model_name(self) -> str:
        return self._model_name

    def get_model_info(self) -> dict:
        """Return info about the current model configuration."""
        return {
            "model": self._model_name,
            "provider": "HuggingFace (local)",
            "temperature": settings.llm.temperature,
            "max_new_tokens": self._max_new_tokens,
            "loaded": self._is_loaded,
            "device": "CPU",
        }

    def unload(self):
        """Free memory by unloading the model."""
        if self._model is not None:
            del self._model
            del self._tokenizer
            del self._pipe
            del self._llm
            self._model = None
            self._tokenizer = None
            self._pipe = None
            self._llm = None
            self._is_loaded = False

            import gc
            gc.collect()
            logger.info("LLM unloaded from memory")


# ─── BANKING PROMPT TEMPLATES ────────────────────────────

class BankingPrompts:
    """Pre-built prompt templates — kept SHORT for faster generation."""

    from langchain_core.prompts import PromptTemplate

    ROUTE_QUERY = PromptTemplate(
        input_variables=["user_query"],
        template="""Classify this query into ONE category:
customer_service, fraud_detection, loan_officer, financial_advisor, kyc

Query: {user_query}

Category:"""
    )

    CUSTOMER_SERVICE = PromptTemplate(
        input_variables=["customer_name", "query", "account_info", "context"],
        template="""Customer: {customer_name}
Account Info: {account_info}
Context: {context}

Query: {query}

Provide a helpful, concise response."""
    )

    FRAUD_ANALYSIS = PromptTemplate(
        input_variables=["transaction_data", "customer_profile", "alert_history"],
        template="""Analyze for fraud:
Transactions: {transaction_data}
Customer: {customer_profile}
Alerts: {alert_history}

Give: Risk Level, Reasoning, Action."""
    )

    LOAN_ASSESSMENT = PromptTemplate(
        input_variables=["customer_name", "credit_score", "income_info", "loan_request", "existing_loans"],
        template="""Loan Assessment:
Customer: {customer_name}, Credit: {credit_score}
Info: {income_info}
Request: {loan_request}
Existing: {existing_loans}

Give: Eligibility, Rate, Key factors."""
    )

    FINANCIAL_ADVICE = PromptTemplate(
        input_variables=["customer_name", "spending_data", "financial_summary", "query"],
        template="""Financial Advice for {customer_name}:
Spending: {spending_data}
Summary: {financial_summary}

Question: {query}

Give 2-3 practical tips."""
    )

    KYC_VERIFICATION = PromptTemplate(
        input_variables=["customer_name", "documents", "verification_status", "query"],
        template="""KYC Status for {customer_name}:
Documents: {documents}
Status: {verification_status}

Query: {query}

Give status and next steps."""
    )


# Singleton instances
llm_provider = LLMProvider()
banking_prompts = BankingPrompts()