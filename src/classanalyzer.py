"""
Class Analysis Tool - CONFIGURED FOR YOUR PROJECT
Ready to run with your Train-v0 dataset

BEFORE RUNNING:
1. Check the paths below match your system
2. Make sure you have labels.csv (or run create_labels_csv.py first)
3. Install packages: pip install pandas numpy PyPDF2 pdfplumber python-docx
4. Run: python class_analyzer_configured.py
"""

import os
import re
from collections import defaultdict, Counter
import pandas as pd
from pathlib import Path
import numpy as np

# Try importing optional dependencies
try:
    import PyPDF2
    HAS_PYPDF2 = True
except ImportError:
    HAS_PYPDF2 = False
    print("Warning: PyPDF2 not installed. Install with: pip install PyPDF2")

try:
    import pdfplumber
    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False
    print("Warning: pdfplumber not installed. Install with: pip install pdfplumber")

try:
    from docx import Document
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False
    print("Warning: python-docx not installed. Install with: pip install python-docx")


# ========================================
# YOUR CONFIGURATION
# ========================================

# CHOOSE YOUR OPERATING SYSTEM (uncomment the right section)

# ===== WINDOWS =====
# CONFIG = {
#     'data_dir': 'C:/Users/myosandarkyaw/DocuClassAI/Train-v0',
#     'labels_file': 'C:/Users/myosandarkyaw/DocuClassAI/labels.csv',
#     'output_report': 'class_analysis_report.md',
#     'max_documents': 100,  # Start with 100, then change to None for all
# }

# ===== MAC ===== (ACTIVE)
CONFIG = {
    'data_dir': '/Users/myosandarkyaw/DocuClassAI/Train-v0',
    'labels_file': '/Users/myosandarkyaw/DocuClassAI/labels.csv',
    'output_report': 'class_analysis_report.md',
    'max_documents': 100,
}

# ===== LINUX =====
# CONFIG = {
#     'data_dir': '/home/myosandarkyaw/DocuClassAI/Train-v0',
#     'labels_file': '/home/myosandarkyaw/DocuClassAI/labels.csv',
#     'output_report': 'class_analysis_report.md',
#     'max_documents': 100,
# }

# ========================================


class PlanningDocumentAnalyzer:
    def __init__(self, data_dir, labels_file):
        """Initialize analyzer"""
        self.data_dir = Path(data_dir)
        
        # Check if directory exists
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {data_dir}")
        
        # Load labels
        if not Path(labels_file).exists():
            raise FileNotFoundError(f"Labels file not found: {labels_file}")
        
        print(f"Loading labels from: {labels_file}")
        self.labels_df = pd.read_csv(labels_file)
        
        # Validate CSV columns
        required_cols = ['filename', 'class_label']
        if not all(col in self.labels_df.columns for col in required_cols):
            raise ValueError(f"Labels CSV must have columns: {required_cols}")
        
        print(f"Loaded {len(self.labels_df)} document labels")
        print(f"Found {self.labels_df['class_label'].nunique()} unique classes")
        
        self.class_stats = defaultdict(lambda: {
            'count': 0,
            'lengths': [],
            'page_counts': [],
            'has_tables': 0,
            'has_money': 0,
            'has_dates': 0,
            'keywords': Counter(),
            'formats': Counter(),
            'word_counts': [],
            'failed_extraction': 0
        })
        
    def extract_text_from_pdf(self, filepath):
        """Extract text from PDF"""
        # Try pdfplumber first (better for tables)
        if HAS_PDFPLUMBER:
            try:
                with pdfplumber.open(filepath) as pdf:
                    text = ""
                    page_count = len(pdf.pages)
                    has_tables = False
                    
                    for page in pdf.pages:
                        page_text = page.extract_text()
                        if page_text:
                            text += page_text
                        if page.extract_tables():
                            has_tables = True
                            
                    if text:
                        return text, page_count, has_tables
            except Exception as e:
                print(f"pdfplumber failed for {filepath.name}: {e}")
        
        # Fallback to PyPDF2
        if HAS_PYPDF2:
            try:
                with open(filepath, 'rb') as f:
                    reader = PyPDF2.PdfReader(f)
                    text = ""
                    for page in reader.pages:
                        page_text = page.extract_text()
                        if page_text:
                            text += page_text
                    if text:
                        return text, len(reader.pages), False
            except Exception as e:
                print(f"PyPDF2 failed for {filepath.name}: {e}")
        
        return "", 0, False
    
    def extract_text_from_docx(self, filepath):
        """Extract text from DOCX"""
        if not HAS_DOCX:
            return "", 0, False
            
        try:
            doc = Document(filepath)
            text = "\n".join([para.text for para in doc.paragraphs])
            page_count = len(doc.sections)  # Approximate
            has_tables = len(doc.tables) > 0
            return text, max(1, page_count), has_tables
        except Exception as e:
            print(f"DOCX extraction failed for {filepath.name}: {e}")
            return "", 0, False
    
    def detect_features(self, text):
        """Detect key features in document text"""
        features = {
            'has_money': bool(re.search(r'£[\d,]+|GBP|USD|\$[\d,]+', text)),
            'has_dates': bool(re.search(r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}', text)),
            'has_planning_ref': bool(re.search(r'PA\d+|[A-Z]{2}\d{2}/\d+', text)),
            'has_address': bool(re.search(r'\d+\s+[A-Z][a-z]+\s+(Street|Road|Avenue|Lane)', text)),
        }
        return features
    
    def extract_keywords(self, text, n=50):
        """Extract most common words (simple approach)"""
        # Extended stop words list
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
                      'of', 'with', 'by', 'from', 'this', 'that', 'will', 'be', 'is', 'are',
                      'was', 'were', 'been', 'have', 'has', 'had', 'do', 'does', 'did',
                      'can', 'could', 'should', 'would', 'may', 'might', 'must', 'shall',
                      'which', 'who', 'what', 'where', 'when', 'why', 'how', 'all', 'each',
                      'every', 'both', 'few', 'more', 'most', 'other', 'some', 'such'}
        
        words = re.findall(r'\b[a-z]{4,}\b', text.lower())
        words = [w for w in words if w not in stop_words]
        return Counter(words).most_common(n)
    
    def analyze_document(self, filepath, class_label):
        """Analyze a single document"""
        ext = filepath.suffix.lower()
        
        # Extract text based on format
        if ext == '.pdf':
            text, page_count, has_tables = self.extract_text_from_pdf(filepath)
            doc_format = 'PDF'
        elif ext in ['.docx', '.doc']:
            text, page_count, has_tables = self.extract_text_from_docx(filepath)
            doc_format = 'DOCX'
        else:
            print(f"Unsupported format: {filepath.name}")
            return  # Skip unsupported formats
        
        if not text or len(text) < 50:
            self.class_stats[class_label]['failed_extraction'] += 1
            return  # Skip if extraction failed or text too short
        
        # Detect features
        features = self.detect_features(text)
        keywords = self.extract_keywords(text)
        word_count = len(text.split())
        
        # Update class statistics
        stats = self.class_stats[class_label]
        stats['count'] += 1
        stats['page_counts'].append(page_count)
        stats['word_counts'].append(word_count)
        stats['has_tables'] += int(has_tables)
        stats['has_money'] += int(features['has_money'])
        stats['has_dates'] += int(features['has_dates'])
        stats['keywords'].update(dict(keywords))
        stats['formats'][doc_format] += 1
    
    def analyze_all(self, max_docs=None):
        """Analyze all documents in dataset"""
        print("\n" + "="*60)
        print("Starting document analysis...")
        print("="*60 + "\n")
        
        total_docs = len(self.labels_df) if max_docs is None else min(len(self.labels_df), max_docs)
        processed = 0
        
        for idx, row in self.labels_df.iterrows():
            if max_docs and processed >= max_docs:
                print(f"\nReached maximum document limit: {max_docs}")
                break
                
            filename = row['filename']
            class_label = row['class_label']
            filepath = self.data_dir / filename
            
            if filepath.exists():
                try:
                    self.analyze_document(filepath, class_label)
                    processed += 1
                except Exception as e:
                    print(f"Error processing {filename}: {e}")
                
                if processed % 100 == 0:
                    print(f"Processed {processed}/{total_docs} documents ({processed/total_docs*100:.1f}%)...")
            else:
                print(f"Warning: File not found - {filename}")
        
        print(f"\n{'='*60}")
        print(f"Analysis complete! Processed {processed} documents.")
        print("="*60 + "\n")
    
    def generate_report(self, output_file='class_analysis_report.md'):
        """Generate markdown report"""
        
        total_docs = sum(stats['count'] for stats in self.class_stats.values())
        
        if total_docs == 0:
            print("ERROR: No documents were successfully processed!")
            return ""
        
        report = "# Planning Document Class Analysis Report\n\n"
        report += f"**Generated**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        report += f"**Total Documents Analyzed**: {total_docs:,}\n\n"
        report += f"**Total Classes**: {len(self.class_stats)}\n\n"
        
        # Summary statistics
        report += "## Dataset Summary\n\n"
        report += "| Metric | Value |\n"
        report += "|--------|-------|\n"
        report += f"| Total Documents | {total_docs:,} |\n"
        report += f"| Unique Classes | {len(self.class_stats)} |\n"
        
        all_word_counts = [w for stats in self.class_stats.values() for w in stats['word_counts']]
        if all_word_counts:
            report += f"| Avg Document Length | {np.mean(all_word_counts):,.0f} words |\n"
            report += f"| Median Document Length | {np.median(all_word_counts):,.0f} words |\n"
        
        report += "\n---\n\n"
        
        # Sort classes by count (descending)
        sorted_classes = sorted(self.class_stats.items(), 
                               key=lambda x: x[1]['count'], 
                               reverse=True)
        
        for class_name, stats in sorted_classes:
            count = stats['count']
            percentage = (count / total_docs * 100) if total_docs > 0 else 0
            
            report += f"## Class: {class_name}\n\n"
            report += f"### Overview\n"
            report += f"- **Document Count**: {count:,}\n"
            report += f"- **Dataset Percentage**: {percentage:.2f}%\n"
            
            # Status determination
            if count == 0:
                status = "⚠️ MISSING (Zero examples)"
            elif count < 50:
                status = "⚠️ Severely Underrepresented"
            elif count < 100:
                status = "⚠️ Underrepresented"
            elif count < 200:
                status = "✓ Moderately Represented"
            else:
                status = "✓✓ Well-represented"
            
            report += f"- **Status**: {status}\n"
            report += f"- **Imbalance Ratio**: 1:{total_docs/count:.1f} (vs dataset)\n\n"
            
            if count > 0:
                # Length statistics
                pages = stats['page_counts']
                words = stats['word_counts']
                
                report += f"### Document Characteristics\n"
                report += f"- **Page Range**: {min(pages)}-{max(pages)} pages\n"
                report += f"- **Average Pages**: {np.mean(pages):.1f} pages\n"
                report += f"- **Median Pages**: {np.median(pages):.1f} pages\n"
                report += f"- **Word Count Range**: {min(words):,}-{max(words):,} words\n"
                report += f"- **Average Word Count**: {np.mean(words):,.0f} words\n"
                report += f"- **Primary Format**: {stats['formats'].most_common(1)[0][0] if stats['formats'] else 'Unknown'}\n\n"
                
                # Token estimate (rough)
                avg_tokens = np.mean(words) * 1.3  # Rough estimate
                report += f"**Chunking Required**: {'✓ YES' if avg_tokens > 512 else '✗ NO'} "
                report += f"(~{avg_tokens:.0f} tokens avg)\n\n"
                
                # Content features
                report += f"### Content Features\n"
                report += f"- **Documents with Tables**: {stats['has_tables']}/{count} ({stats['has_tables']/count*100:.1f}%)\n"
                report += f"- **Documents with Monetary Values**: {stats['has_money']}/{count} ({stats['has_money']/count*100:.1f}%)\n"
                report += f"- **Documents with Dates**: {stats['has_dates']}/{count} ({stats['has_dates']/count*100:.1f}%)\n"
                
                if stats['failed_extraction'] > 0:
                    report += f"- **⚠️ Failed Extractions**: {stats['failed_extraction']}\n"
                
                report += "\n"
                
                # Top keywords
                report += f"### Top Keywords (Potential Features)\n"
                top_keywords = stats['keywords'].most_common(10)
                if top_keywords:
                    for i, (word, freq) in enumerate(top_keywords, 1):
                        report += f"{i}. `{word}` ({freq} occurrences)\n"
                else:
                    report += "*No distinctive keywords found*\n"
                report += "\n"
            
            report += "---\n\n"
        
        # Save report
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"✓ Report saved to: {output_file}")
        return report
    
    def generate_confusion_matrix_candidates(self):
        """Identify classes that might be confused based on keyword overlap"""
        print("\n" + "="*60)
        print("Analyzing potential class confusion...")
        print("="*60 + "\n")
        
        classes = [c for c in self.class_stats.keys() if self.class_stats[c]['count'] > 0]
        confusion_candidates = []
        
        for i, class1 in enumerate(classes):
            keywords1 = set(dict(self.class_stats[class1]['keywords'].most_common(20)).keys())
            
            for class2 in classes[i+1:]:
                keywords2 = set(dict(self.class_stats[class2]['keywords'].most_common(20)).keys())
                
                if not keywords1 or not keywords2:
                    continue
                
                overlap = keywords1.intersection(keywords2)
                overlap_ratio = len(overlap) / max(len(keywords1), len(keywords2), 1)
                
                if overlap_ratio > 0.3:  # 30% keyword overlap
                    confusion_candidates.append({
                        'class1': class1,
                        'class2': class2,
                        'overlap_ratio': overlap_ratio,
                        'common_keywords': list(overlap)[:5]
                    })
        
        # Sort by overlap ratio
        confusion_candidates.sort(key=lambda x: x['overlap_ratio'], reverse=True)
        
        if confusion_candidates:
            print("**Classes Most Likely to Be Confused:**\n")
            for idx, item in enumerate(confusion_candidates[:10], 1):
                print(f"{idx}. **{item['class1']}** ↔ **{item['class2']}**")
                print(f"   Overlap: {item['overlap_ratio']*100:.1f}%")
                print(f"   Common keywords: {', '.join(item['common_keywords'])}\n")
        else:
            print("No significant keyword overlap found between classes.")
        
        return confusion_candidates


def main():
    """Main execution function"""
    
    print("\n" + "="*60)
    print("DocuClassAI - Planning Document Class Analyzer")
    print("Train-v0 Dataset Analysis")
    print("="*60 + "\n")
    
    # Check dependencies
    missing_deps = []
    if not HAS_PYPDF2:
        missing_deps.append("PyPDF2")
    if not HAS_PDFPLUMBER:
        missing_deps.append("pdfplumber")
    if not HAS_DOCX:
        missing_deps.append("python-docx")
    
    if missing_deps:
        print("⚠️ WARNING: Missing dependencies:")
        for dep in missing_deps:
            print(f"   - {dep}")
        print("\nInstall with:")
        print(f"   pip install {' '.join(missing_deps)}")
        print("\nContinuing with available extractors...\n")
    
    try:
        # Initialize analyzer
        print(f"Configuration:")
        print(f"  Data directory: {CONFIG['data_dir']}")
        print(f"  Labels file: {CONFIG['labels_file']}")
        print(f"  Max documents: {CONFIG['max_documents'] or 'ALL'}\n")
        
        analyzer = PlanningDocumentAnalyzer(
            data_dir=CONFIG['data_dir'],
            labels_file=CONFIG['labels_file']
        )
        
        # Run analysis
        analyzer.analyze_all(max_docs=CONFIG['max_documents'])
        
        # Generate report
        analyzer.generate_report(CONFIG['output_report'])
        
        # Identify confusion candidates
        analyzer.generate_confusion_matrix_candidates()
        
        print("\n" + "="*60)
        print("✓ Analysis complete!")
        print(f"✓ Report saved to: {CONFIG['output_report']}")
        print("="*60 + "\n")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        print("\nPlease check:")
        print("  1. Your file paths are correct")
        print("  2. Your labels.csv has columns: filename, class_label")
        print("  3. Your documents are accessible")
        raise


if __name__ == "__main__":
    main()