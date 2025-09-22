# analysis/data_analysis.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import data_cleaning
from wordcloud import WordCloud
from collections import Counter
import re

class CORD19Analyzer:
    def __init__(self, cleaned_df):
        """Initialize with cleaned dataframe"""
        self.df = cleaned_df
        
    def temporal_analysis(self):
        """Analyze publications over time"""
        print("Performing temporal analysis...")
        
        # Publications by year
        yearly_counts = self.df['publication_year'].value_counts().sort_index()
        
        # Plot
        plt.figure(figsize=(12, 6))
        plt.subplot(1, 2, 1)
        yearly_counts.plot(kind='bar', color='skyblue')
        plt.title('Publications by Year')
        plt.xlabel('Year')
        plt.ylabel('Number of Publications')
        plt.xticks(rotation=45)
        
        # Monthly distribution for latest year
        latest_year = yearly_counts.index.max()
        monthly_data = self.df[self.df['publication_year'] == latest_year]
        monthly_counts = monthly_data['publication_month'].value_counts().sort_index()
        
        plt.subplot(1, 2, 2)
        monthly_counts.plot(kind='bar', color='lightcoral')
        plt.title(f'Publications by Month ({int(latest_year)})')
        plt.xlabel('Month')
        plt.ylabel('Number of Publications')
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.show()
        
        return yearly_counts
    
    def journal_analysis(self, top_n=15):
        """Analyze publications by journal"""
        print("Analyzing journal distribution...")
        
        journal_counts = self.df['journal'].value_counts().head(top_n)
        
        plt.figure(figsize=(12, 8))
        journal_counts.plot(kind='barh', color='lightgreen')
        plt.title(f'Top {top_n} Journals by Publication Count')
        plt.xlabel('Number of Publications')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.show()
        
        return journal_counts
    
    def text_analysis(self, column='title', top_n=20):
        """Analyze text content (titles or abstracts)"""
        print(f"Performing text analysis on {column}...")
        
        # Combine all text
        all_text = ' '.join(self.df[column].astype(str).dropna())
        
        # Clean text
        words = re.findall(r'\b[a-zA-Z]{3,}\b', all_text.lower())
        
        # Remove common stop words
        stop_words = {'the', 'and', 'of', 'in', 'to', 'a', 'for', 'with', 'on', 'by', 
                     'as', 'an', 'this', 'that', 'these', 'those', 'from', 'is', 'are',
                     'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does',
                     'did', 'will', 'would', 'could', 'should', 'may', 'might', 'must'}
        
        filtered_words = [word for word in words if word not in stop_words]
        
        # Get word frequencies
        word_freq = Counter(filtered_words)
        common_words = word_freq.most_common(top_n)
        
        # Plot word frequencies
        words, counts = zip(*common_words)
        
        plt.figure(figsize=(12, 8))
        plt.barh(words, counts, color='orange')
        plt.title(f'Top {top_n} Most Frequent Words in {column.capitalize()}s')
        plt.xlabel('Frequency')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.show()
        
        # Create word cloud
        plt.figure(figsize=(12, 6))
        wordcloud = WordCloud(width=800, height=400, background_color='white').generate(' '.join(filtered_words))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title(f'Word Cloud for {column.capitalize()}s')
        plt.tight_layout()
        plt.show()
        
        return common_words
    
    def source_analysis(self):
        """Analyze paper distribution by source"""
        print("Analyzing source distribution...")
        
        # Count papers by source (using source_x columns if available)
        source_columns = [col for col in self.df.columns if 'source' in col.lower()]
        
        if source_columns:
            plt.figure(figsize=(12, 6))
            
            for i, source_col in enumerate(source_columns[:3], 1):  # Limit to first 3 source columns
                plt.subplot(1, 3, i)
                source_counts = self.df[source_col].value_counts().head(10)
                source_counts.plot(kind='pie', autopct='%1.1f%%')
                plt.title(f'Distribution by {source_col}')
                plt.ylabel('')
            
            plt.tight_layout()
            plt.show()
        
        return source_columns
    
    def comprehensive_analysis(self):
        """Run all analyses and generate comprehensive report"""
        print("Starting comprehensive analysis...")
        
        results = {}
        
        # Temporal analysis
        results['yearly_counts'] = self.temporal_analysis()
        
        # Journal analysis
        results['journal_counts'] = self.journal_analysis()
        
        # Text analysis
        results['title_words'] = self.text_analysis('title')
        results['abstract_words'] = self.text_analysis('abstract')
        
        # Source analysis
        results['source_columns'] = self.source_analysis()
        
        # Basic statistics
        results['basic_stats'] = {
            'total_papers': len(self.df),
            'papers_with_abstract': self.df['has_abstract'].sum(),
            'papers_with_pdf': self.df['has_pdf'].sum(),
            'earliest_year': self.df['publication_year'].min(),
            'latest_year': self.df['publication_year'].max(),
            'unique_journals': self.df['journal'].nunique()
        }
        
        print("\n" + "="*50)
        print("COMPREHENSIVE ANALYSIS SUMMARY")
        print("="*50)
        
        for key, value in results['basic_stats'].items():
            print(f"{key.replace('_', ' ').title()}: {value}")
        
        return results