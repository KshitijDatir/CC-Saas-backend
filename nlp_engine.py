import spacy
import networkx as nx
from nltk.tokenize import sent_tokenize
from nltk.corpus import stopwords
import nltk
from collections import defaultdict, Counter
import re

# Download NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Load spaCy model
nlp = spacy.load("en_core_web_sm")

# ============================================================
# ENTITY EXTRACTION (Concepts)
# ============================================================

class ConceptExtractor:
    """Extract key concepts from text using NER and TF-IDF"""
    
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
    
    def extract_concepts(self, text: str, top_n: int = 10) -> list:
        """
        Extract key concepts using:
        1. Named Entity Recognition (spaCy)
        2. Noun Phrase extraction
        3. Frequency analysis
        """
        doc = nlp(text)
        concepts = {}
        
        # Extract Named Entities (PERSON, ORG, GPE, PRODUCT, etc.)
        for ent in doc.ents:
            if len(ent.text.split()) <= 3:  # Keep short entities
                label = ent.label_
                text_lower = ent.text.lower()
                if text_lower not in concepts:
                    concepts[text_lower] = {
                        "text": ent.text,
                        "type": label,
                        "score": 2.0  # NER entities get high score
                    }
        
        # Extract noun phrases (important terms)
        noun_phrases = self._extract_noun_phrases(doc)
        for phrase, count in noun_phrases.items():
            if phrase not in concepts:
                concepts[phrase] = {
                    "text": phrase.title(),
                    "type": "CONCEPT",
                    "score": min(count / 5, 1.0)  # Normalize count
                }
        
        # Sort by score and return top N
        sorted_concepts = sorted(
            concepts.values(),
            key=lambda x: x["score"],
            reverse=True
        )[:top_n]
        
        return sorted_concepts
    
    def _extract_noun_phrases(self, doc) -> dict:
        """Extract noun phrases and their frequencies"""
        phrases = Counter()
        
        for chunk in doc.noun_chunks:
            text = chunk.text.lower()
            # Filter out stopwords and short phrases
            if text not in self.stop_words and len(text) > 2:
                phrases[text] += 1
        
        return dict(phrases)
    
    def get_concept_definitions(self, text: str, concepts: list) -> dict:
        """Extract sentences that define each concept"""
        sentences = sent_tokenize(text)
        definitions = {}
        
        for concept in concepts:
            concept_text = concept["text"].lower()
            for sentence in sentences:
                if concept_text in sentence.lower():
                    definitions[concept["text"]] = sentence.strip()
                    break
            
            # Fallback: use concept type as description
            if concept["text"] not in definitions:
                definitions[concept["text"]] = f"{concept['type']} concept"
        
        return definitions

# ============================================================
# RELATIONSHIP EXTRACTION
# ============================================================

class RelationshipExtractor:
    """Extract relationships between entities using dependency parsing"""
    
    def extract_relationships(self, text: str, concepts: list) -> list:
        """
        Extract relationships between concepts using:
        1. Dependency parsing (spaCy)
        2. Pattern matching
        """
        doc = nlp(text)
        concept_texts = [c["text"].lower() for c in concepts]
        relationships = []
        seen = set()
        
        # Method 1: Dependency-based relationships
        for token in doc:
            if token.dep_ in ["nsubj", "dobj", "attr"]:  # Subject, Object, Attribute
                for concept in concept_texts:
                    concept_tokens = concept.split()
                    # Check if concept appears in sentence
                    sentence = token.sent.text.lower()
                    
                    if concept in sentence:
                        # Build relationship
                        rel_tuple = (concept, token.lemma_, "related_to")
                        rel_key = f"{rel_tuple[0]}-{rel_tuple[2]}-{rel_tuple[1]}"
                        
                        if rel_key not in seen:
                            relationships.append({
                                "source": rel_tuple[0].title(),
                                "relation": rel_tuple[2],
                                "target": rel_tuple[1].title(),
                                "confidence": 0.8
                            })
                            seen.add(rel_key)
        
        # Method 2: Verb-based relationships
        relationships.extend(self._extract_verb_relationships(doc, concept_texts))
        
        # Limit to top relationships
        return relationships[:15]
    
    def _extract_verb_relationships(self, doc, concepts: list) -> list:
        """Extract relationships based on verbs"""
        relationships = []
        seen = set()
        
        for sent in doc.sents:
            verbs = [token for token in sent if token.pos_ == "VERB"]
            
            for verb in verbs:
                # Find concepts in sentence
                concepts_in_sent = []
                for concept in concepts:
                    if concept.lower() in sent.text.lower():
                        concepts_in_sent.append(concept)
                
                # Create relationships between pairs
                if len(concepts_in_sent) >= 2:
                    for i in range(len(concepts_in_sent) - 1):
                        rel_tuple = (
                            concepts_in_sent[i],
                            verb.lemma_,
                            concepts_in_sent[i + 1]
                        )
                        rel_key = f"{rel_tuple[0]}-{rel_tuple[1]}-{rel_tuple[2]}"
                        
                        if rel_key not in seen:
                            relationships.append({
                                "source": rel_tuple[0].title(),
                                "relation": rel_tuple[1].upper(),
                                "target": rel_tuple[2].title(),
                                "confidence": 0.7
                            })
                            seen.add(rel_key)
        
        return relationships

# ============================================================
# KNOWLEDGE GRAPH BUILDER
# ============================================================

class KnowledgeGraphBuilder:
    """Build and analyze knowledge graphs"""
    
    def __init__(self):
        self.graph = nx.DiGraph()
    
    def build_graph(self, concepts: list, relationships: list) -> nx.DiGraph:
        """Build a knowledge graph from concepts and relationships"""
        self.graph.clear()
        
        # Add nodes (concepts)
        for concept in concepts:
            self.graph.add_node(
                concept["text"],
                type=concept["type"],
                score=concept["score"]
            )
        
        # Add edges (relationships)
        for rel in relationships:
            self.graph.add_edge(
                rel["source"],
                rel["target"],
                label=rel["relation"],
                confidence=rel["confidence"]
            )
        
        return self.graph
    
    def get_centrality_ranking(self) -> list:
        """Rank concepts by importance (PageRank)"""
        if len(self.graph) == 0:
            return []
        
        centrality = nx.pagerank(self.graph)
        sorted_nodes = sorted(
            centrality.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return sorted_nodes
    
    def get_connected_components(self) -> list:
        """Get clusters of related concepts"""
        # Convert to undirected for components
        undirected = self.graph.to_undirected()
        components = list(nx.connected_components(undirected))
        return components

# ============================================================
# INTELLIGENT COMPRESSION
# ============================================================

class TextCompressor:
    """Compress text intelligently based on importance"""
    
    @staticmethod
    def score_sentence_importance(sent: str, concepts: list, doc) -> float:
        """
        Score a sentence based on:
        1. Number of key concepts it contains
        2. Position in text
        3. Length (prefer medium-length sentences)
        """
        score = 0.0
        concept_texts = [c["text"].lower() for c in concepts]
        
        # Concept matching (40% weight)
        concepts_found = sum(
            1 for concept in concept_texts
            if concept in sent.lower()
        )
        score += (concepts_found / max(len(concept_texts), 1)) * 0.4
        
        # Length bonus (20% weight) - prefer medium length
        words = len(sent.split())
        if 10 <= words <= 30:
            score += 0.2
        
        # Non-stopword density (40% weight)
        stop_words = set(stopwords.words('english'))
        non_stop = [w for w in sent.split() if w.lower() not in stop_words]
        if len(sent.split()) > 0:
            score += (len(non_stop) / len(sent.split())) * 0.4
        
        return min(score, 1.0)
    
    @staticmethod
    def compress_text(text: str, concepts: list, target_reduction: float = 0.8) -> str:
        """
        Compress text by keeping only important sentences
        target_reduction: 0.8 = keep 20% of original
        """
        sentences = sent_tokenize(text)
        doc = nlp(text)
        
        # Score each sentence
        scored_sentences = []
        for i, sent in enumerate(sentences):
            score = TextCompressor.score_sentence_importance(sent, concepts, doc)
            scored_sentences.append((sent, score, i))
        
        # Keep top sentences
        num_to_keep = max(1, int(len(sentences) * (1 - target_reduction)))
        top_sentences = sorted(scored_sentences, key=lambda x: x[1], reverse=True)[:num_to_keep]
        
        # Reorder by original position
        top_sentences.sort(key=lambda x: x[2])
        compressed = " ".join([sent for sent, _, _ in top_sentences])
        
        return compressed

# ============================================================
# MAIN NLP ENGINE
# ============================================================

class AIContextEngine:
    """Main engine combining all NLP components"""
    
    def __init__(self):
        self.concept_extractor = ConceptExtractor()
        self.relationship_extractor = RelationshipExtractor()
        self.graph_builder = KnowledgeGraphBuilder()
        self.compressor = TextCompressor()
    
    def process(self, text: str, use_compression: bool = True) -> dict:
        """
        Process text and return structured context
        
        Returns:
        {
            "concepts": [...],
            "relationships": [...],
            "insights": [...],
            "graph_stats": {...},
            "compressed_text": "..."
        }
        """
        
        try:
            # Step 1: Extract concepts
            concepts = self.concept_extractor.extract_concepts(text, top_n=10)
            concept_definitions = self.concept_extractor.get_concept_definitions(text, concepts)
            
            # Step 2: Extract relationships
            relationships = self.relationship_extractor.extract_relationships(text, concepts)
            
            # Step 3: Build knowledge graph
            graph = self.graph_builder.build_graph(concepts, relationships)
            
            # Step 4: Get insights (graph-based)
            centrality = self.graph_builder.get_centrality_ranking()
            components = self.graph_builder.get_connected_components()
            
            insights = self._generate_insights(centrality, concepts, relationships)
            
            # Step 5: Compress text
            compressed_text = ""
            if use_compression:
                compressed_text = self.compressor.compress_text(text, concepts, target_reduction=0.8)
            
            return {
                "concepts": [
                    {
                        "name": c["text"],
                        "type": c["type"],
                        "definition": concept_definitions.get(c["text"], ""),
                        "score": round(c["score"], 3)
                    }
                    for c in concepts
                ],
                "relationships": relationships,
                "insights": insights,
                "graph_stats": {
                    "total_concepts": len(concepts),
                    "total_relationships": len(relationships),
                    "num_clusters": len(components),
                    "average_connections": len(relationships) / max(len(concepts), 1)
                },
                "compressed_text": compressed_text if use_compression else ""
            }
        
        except Exception as e:
            return {
                "error": f"NLP processing error: {str(e)}",
                "concepts": [],
                "relationships": [],
                "insights": []
            }
    
    def _generate_insights(self, centrality: list, concepts: list, relationships: list) -> list:
        """Generate insights from graph analysis"""
        insights = []
        
        # Insight 1: Most important concepts
        if centrality:
            top_concept = centrality[0][0]
            insights.append(f"Central concept: {top_concept}")
        
        # Insight 2: Number of relationships
        if relationships:
            insights.append(f"High interconnectedness: {len(relationships)} relationships identified")
        
        # Insight 3: Complexity
        if len(concepts) > 0:
            complexity = len(relationships) / len(concepts)
            if complexity > 1.5:
                insights.append("Complex topic with many interconnections")
            elif complexity > 0.5:
                insights.append("Moderately connected concepts")
            else:
                insights.append("Simple structure with limited relationships")
        
        return insights

# ============================================================
# FORMATTING
# ============================================================

def format_output(nlp_result: dict, include_details: bool = True) -> str:
    """Format NLP results into readable context"""
    
    output = ""
    
    # Concepts
    output += "CONCEPTS:\n"
    for concept in nlp_result.get("concepts", []):
        output += f"- {concept['name']}: {concept['definition']}\n"
    
    output += "\nRELATIONSHIPS:\n"
    for rel in nlp_result.get("relationships", [])[:10]:  # Top 10
        output += f"- {rel['source']} → {rel['relation']} → {rel['target']}\n"
    
    output += "\nINSIGHTS:\n"
    for insight in nlp_result.get("insights", []):
        output += f"- {insight}\n"
    
    if include_details:
        output += "\nGRAPH STATS:\n"
        stats = nlp_result.get("graph_stats", {})
        output += f"- Total Concepts: {stats.get('total_concepts', 0)}\n"
        output += f"- Relationships: {stats.get('total_relationships', 0)}\n"
        output += f"- Clusters: {stats.get('num_clusters', 0)}\n"
    
    return output