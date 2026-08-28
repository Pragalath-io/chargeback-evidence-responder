"""
Hybrid TF-IDF + ontology classifier.

Same architecture pattern as the clinical-text-categorization project:
  1. TF-IDF + cosine similarity gives a soft ranking over reason codes
     using free-text term overlap.
  2. The ontology's seed_terms act as a curated anchor vocabulary per
     class, which corrects the common TF-IDF failure mode on short,
     high-overlap complaint text (e.g. "not received" alone is
     ambiguous between NON_DELIVERY and FRAUD).
  3. Final score = weighted blend of TF-IDF similarity and ontology
     keyword-overlap score. Ties / low-confidence cases are flagged
     as exceptions rather than silently guessed.
"""

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ontology import ONTOLOGY

TFIDF_WEIGHT = 0.55
ONTOLOGY_WEIGHT = 0.45
LOW_CONFIDENCE_MARGIN = 0.08  # if top-2 scores are closer than this, flag as exception


@dataclass
class ClassificationResult:
    case_id: str
    predicted_code: str
    confidence: float
    runner_up_code: str
    runner_up_confidence: float
    is_low_confidence: bool


class ChargebackClassifier:
    def __init__(self):
        self.codes = list(ONTOLOGY.keys())
        # Build one "reference document" per reason code from its seed terms
        self.reference_docs = [" ".join(ONTOLOGY[c].seed_terms) for c in self.codes]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self._reference_matrix = self.vectorizer.fit_transform(self.reference_docs)

    def _ontology_overlap_score(self, text: str, code: str) -> float:
        text_lower = text.lower()
        seed_terms = ONTOLOGY[code].seed_terms
        hits = sum(1 for term in seed_terms if term in text_lower)
        return hits / len(seed_terms)

    def classify(self, case_id: str, dispute_text: str) -> ClassificationResult:
        text_vec = self.vectorizer.transform([dispute_text])
        tfidf_scores = cosine_similarity(text_vec, self._reference_matrix)[0]

        blended = {}
        for i, code in enumerate(self.codes):
            ont_score = self._ontology_overlap_score(dispute_text, code)
            blended[code] = TFIDF_WEIGHT * tfidf_scores[i] + ONTOLOGY_WEIGHT * ont_score

        ranked = sorted(blended.items(), key=lambda kv: kv[1], reverse=True)
        top_code, top_score = ranked[0]
        runner_code, runner_score = ranked[1]

        is_low_conf = bool((top_score - runner_score) < LOW_CONFIDENCE_MARGIN)

        return ClassificationResult(
            case_id=case_id,
            predicted_code=top_code,
            confidence=round(top_score, 4),
            runner_up_code=runner_code,
            runner_up_confidence=round(runner_score, 4),
            is_low_confidence=is_low_conf,
        )
