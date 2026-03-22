"""
HuggingFace Models — Local sentiment analysis, NER, and embeddings.
All models run locally — no API key needed.
Lazy-loaded to save RAM on 6GB machines.
"""

import warnings
from typing import Optional
from config.settings import settings
from utils.logger import get_logger

# Suppress HuggingFace warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

logger = get_logger("hf_models")


class SentimentAnalyzer:
    """
    Analyzes customer sentiment using a lightweight DistilBERT model.
    Useful for: complaint priority, customer satisfaction, escalation decisions.
    """

    def __init__(self):
        self._pipeline = None
        self._model_name = "distilbert-base-uncased-finetuned-sst-2-english"  # ~250MB, smaller than RoBERTa
        logger.info(f"SentimentAnalyzer initialized (lazy load: {self._model_name})")

    def _load_model(self):
        """Lazy load the sentiment model."""
        if self._pipeline is None:
            logger.info(f"Loading sentiment model: {self._model_name}...")
            from transformers import pipeline
            self._pipeline = pipeline(
                "sentiment-analysis",
                model=self._model_name,
                device=-1,  # CPU only
                truncation=True,
                max_length=512,
            )
            logger.info("✅ Sentiment model loaded")

    def analyze(self, text: str) -> dict:
        """
        Analyze sentiment of given text.

        Returns:
            {
                "label": "POSITIVE" | "NEGATIVE",
                "score": 0.0 - 1.0,
                "sentiment": "positive" | "negative" | "neutral",
                "intensity": "strong" | "moderate" | "weak"
            }
        """
        try:
            self._load_model()

            # Truncate long text
            text = text[:500]

            result = self._pipeline(text)[0]
            label = result["label"]
            score = result["score"]

            # Map to simpler categories
            if score < 0.6:
                sentiment = "neutral"
                intensity = "weak"
            elif score < 0.85:
                sentiment = label.lower()
                intensity = "moderate"
            else:
                sentiment = label.lower()
                intensity = "strong"

            return {
                "label": label,
                "score": round(score, 4),
                "sentiment": sentiment,
                "intensity": intensity,
            }

        except Exception as e:
            logger.error(f"Sentiment analysis failed: {e}")
            return {
                "label": "UNKNOWN",
                "score": 0.0,
                "sentiment": "neutral",
                "intensity": "weak",
            }

    def analyze_banking_context(self, text: str) -> dict:
        """
        Enhanced sentiment analysis with banking-specific context.
        Adds urgency and escalation recommendations.
        """
        base = self.analyze(text)

        # Banking-specific keywords that indicate urgency
        urgent_keywords = [
            "fraud", "stolen", "unauthorized", "hacked", "scam",
            "missing money", "wrong deduction", "blocked", "frozen",
            "emergency", "immediately", "urgent"
        ]

        complaint_keywords = [
            "complaint", "worst", "terrible", "unacceptable",
            "disappointed", "angry", "frustrated", "horrible",
            "sue", "lawyer", "report", "escalate"
        ]

        text_lower = text.lower()

        has_urgency = any(kw in text_lower for kw in urgent_keywords)
        has_complaint = any(kw in text_lower for kw in complaint_keywords)

        # Determine priority
        if has_urgency:
            priority = "critical"
            needs_escalation = True
        elif base["sentiment"] == "negative" and base["intensity"] == "strong":
            priority = "high"
            needs_escalation = True
        elif has_complaint or base["sentiment"] == "negative":
            priority = "medium"
            needs_escalation = False
        else:
            priority = "low"
            needs_escalation = False

        return {
            **base,
            "priority": priority,
            "needs_escalation": needs_escalation,
            "has_urgency_keywords": has_urgency,
            "has_complaint_keywords": has_complaint,
        }

    def unload(self):
        """Free memory by unloading the model."""
        if self._pipeline is not None:
            del self._pipeline
            self._pipeline = None
            logger.info("Sentiment model unloaded from memory")


class NERExtractor:
    """
    Named Entity Recognition using BERT-NER.
    Extracts names, locations, organizations from customer messages.
    Useful for: auto-filling forms, extracting merchant names, locations.
    """

    def __init__(self):
        self._pipeline = None
        self._model_name = "dslim/bert-base-NER"  # ~400MB
        logger.info(f"NERExtractor initialized (lazy load: {self._model_name})")

    def _load_model(self):
        """Lazy load the NER model."""
        if self._pipeline is None:
            logger.info(f"Loading NER model: {self._model_name}...")
            from transformers import pipeline
            self._pipeline = pipeline(
                "ner",
                model=self._model_name,
                device=-1,  # CPU only
                aggregation_strategy="simple",
            )
            logger.info("✅ NER model loaded")

    def extract_entities(self, text: str) -> dict:
        """
        Extract named entities from text.

        Returns:
            {
                "persons": ["John Smith"],
                "organizations": ["Bank of America"],
                "locations": ["New York"],
                "misc": ["VISA"],
                "raw_entities": [...]
            }
        """
        try:
            self._load_model()

            text = text[:500]
            results = self._pipeline(text)

            entities = {
                "persons": [],
                "organizations": [],
                "locations": [],
                "misc": [],
                "raw_entities": [],
            }

            for entity in results:
                word = entity["word"].strip()
                label = entity["entity_group"]
                score = round(entity["score"], 4)

                if score < 0.5:  # Skip low confidence
                    continue

                raw = {"word": word, "label": label, "score": score}
                entities["raw_entities"].append(raw)

                if label == "PER":
                    entities["persons"].append(word)
                elif label == "ORG":
                    entities["organizations"].append(word)
                elif label == "LOC":
                    entities["locations"].append(word)
                elif label == "MISC":
                    entities["misc"].append(word)

            # Deduplicate
            for key in ["persons", "organizations", "locations", "misc"]:
                entities[key] = list(set(entities[key]))

            return entities

        except Exception as e:
            logger.error(f"NER extraction failed: {e}")
            return {
                "persons": [],
                "organizations": [],
                "locations": [],
                "misc": [],
                "raw_entities": [],
            }

    def extract_banking_entities(self, text: str) -> dict:
        """
        Extract banking-specific entities using NER + regex patterns.
        """
        import re

        # Standard NER
        entities = self.extract_entities(text)

        text_upper = text.upper()
        text_lower = text.lower()

        # Extract account numbers (pattern: ACC followed by digits)
        account_pattern = r'ACC\d{8,12}'
        entities["account_numbers"] = re.findall(account_pattern, text_upper)

        # Extract transaction IDs
        txn_pattern = r'TXN\d{6,10}'
        entities["transaction_ids"] = re.findall(txn_pattern, text_upper)

        # Extract loan IDs
        loan_pattern = r'LOAN\d{4,8}'
        entities["loan_ids"] = re.findall(loan_pattern, text_upper)

        # Extract complaint IDs
        cmp_pattern = r'CMP\d{4,8}'
        entities["complaint_ids"] = re.findall(cmp_pattern, text_upper)

        # Extract amounts
        amount_pattern = r'\$\s*([\d,]+\.?\d*)'
        amounts = re.findall(amount_pattern, text)
        entities["amounts"] = [float(a.replace(',', '')) for a in amounts]

        # Extract dates
        date_patterns = [
            r'\d{1,2}/\d{1,2}/\d{2,4}',
            r'\d{1,2}-\d{1,2}-\d{2,4}',
            r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+\d{1,2},?\s*\d{4}',
        ]
        entities["dates"] = []
        for pattern in date_patterns:
            entities["dates"].extend(re.findall(pattern, text, re.IGNORECASE))

        # Extract email
        email_pattern = r'[\w.+-]+@[\w-]+\.[\w.-]+'
        entities["emails"] = re.findall(email_pattern, text)

        # Extract phone
        phone_pattern = r'(?:\+1\s?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}'
        entities["phones"] = re.findall(phone_pattern, text)

        return entities

    def unload(self):
        """Free memory by unloading the model."""
        if self._pipeline is not None:
            del self._pipeline
            self._pipeline = None
            logger.info("NER model unloaded from memory")


class EmbeddingModel:
    """
    Sentence embeddings using all-MiniLM-L6-v2 (~80MB — very lightweight).
    Used for: RAG similarity search, query matching, document retrieval.
    """

    def __init__(self):
        self._model = None
        self._model_name = settings.huggingface.embedding_model
        logger.info(f"EmbeddingModel initialized (lazy load: {self._model_name})")

    def _load_model(self):
        """Lazy load the embedding model."""
        if self._model is None:
            logger.info(f"Loading embedding model: {self._model_name}...")
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(
                self._model_name,
                device="cpu",
            )
            logger.info("✅ Embedding model loaded")

    def embed_text(self, text: str) -> list[float]:
        """
        Generate embedding vector for a single text.

        Returns:
            List of floats (384 dimensions for MiniLM)
        """
        try:
            self._load_model()
            embedding = self._model.encode(text, convert_to_numpy=True)
            return embedding.tolist()
        except Exception as e:
            logger.error(f"Embedding failed: {e}")
            return []

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embeddings for multiple texts efficiently.
        """
        try:
            self._load_model()
            embeddings = self._model.encode(
                texts,
                convert_to_numpy=True,
                batch_size=8,
                show_progress_bar=False,
            )
            return embeddings.tolist()
        except Exception as e:
            logger.error(f"Batch embedding failed: {e}")
            return []

    def similarity(self, text1: str, text2: str) -> float:
        """
        Calculate cosine similarity between two texts.

        Returns:
            Float between -1 and 1 (1 = most similar)
        """
        try:
            self._load_model()
            from sentence_transformers import util
            emb1 = self._model.encode(text1, convert_to_numpy=True)
            emb2 = self._model.encode(text2, convert_to_numpy=True)
            score = util.cos_sim(emb1, emb2).item()
            return round(score, 4)
        except Exception as e:
            logger.error(f"Similarity calculation failed: {e}")
            return 0.0

    def find_most_similar(self, query: str, candidates: list[str], top_k: int = 3) -> list[dict]:
        """
        Find the most similar texts to a query from a list of candidates.

        Returns:
            List of {"text": str, "score": float, "index": int}
        """
        try:
            self._load_model()
            from sentence_transformers import util

            query_emb = self._model.encode(query, convert_to_numpy=True)
            candidate_embs = self._model.encode(candidates, convert_to_numpy=True)

            scores = util.cos_sim(query_emb, candidate_embs)[0]

            results = []
            for idx, score in enumerate(scores):
                results.append({
                    "text": candidates[idx],
                    "score": round(score.item(), 4),
                    "index": idx,
                })

            results.sort(key=lambda x: x["score"], reverse=True)
            return results[:top_k]

        except Exception as e:
            logger.error(f"Similarity search failed: {e}")
            return []

    def unload(self):
        """Free memory by unloading the model."""
        if self._model is not None:
            del self._model
            self._model = None
            logger.info("Embedding model unloaded from memory")


class HFModelManager:
    """
    Central manager for all HuggingFace models.
    Handles lazy loading, memory management, and model lifecycle.
    """

    def __init__(self):
        self._sentiment: Optional[SentimentAnalyzer] = None
        self._ner: Optional[NERExtractor] = None
        self._embeddings: Optional[EmbeddingModel] = None
        logger.info("HFModelManager initialized")

    @property
    def sentiment(self) -> SentimentAnalyzer:
        """Get sentiment analyzer (lazy loaded)."""
        if self._sentiment is None:
            self._sentiment = SentimentAnalyzer()
        return self._sentiment

    @property
    def ner(self) -> NERExtractor:
        """Get NER extractor (lazy loaded)."""
        if self._ner is None:
            self._ner = NERExtractor()
        return self._ner

    @property
    def embeddings(self) -> EmbeddingModel:
        """Get embedding model (lazy loaded)."""
        if self._embeddings is None:
            self._embeddings = EmbeddingModel()
        return self._embeddings

    def free_memory(self, keep_embeddings: bool = True):
        """
        Unload models to free RAM.
        Keeps embeddings by default since they're smallest and most used.
        """
        logger.info("Freeing HF model memory...")
        if self._sentiment:
            self._sentiment.unload()
        if self._ner:
            self._ner.unload()
        if not keep_embeddings and self._embeddings:
            self._embeddings.unload()

        # Force garbage collection
        import gc
        gc.collect()
        logger.info("✅ Memory freed")

    def get_status(self) -> dict:
        """Get loading status of all models."""
        return {
            "sentiment": {
                "loaded": self._sentiment is not None and self._sentiment._pipeline is not None,
                "model": "distilbert-base-uncased-finetuned-sst-2-english",
                "size": "~250MB",
            },
            "ner": {
                "loaded": self._ner is not None and self._ner._pipeline is not None,
                "model": "dslim/bert-base-NER",
                "size": "~400MB",
            },
            "embeddings": {
                "loaded": self._embeddings is not None and self._embeddings._model is not None,
                "model": settings.huggingface.embedding_model,
                "size": "~80MB",
            },
        }


# Singleton instance
hf_models = HFModelManager()