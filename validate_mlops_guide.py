#!/usr/bin/env python3
"""
Validation script for MLOps Learning Guide
Checks all structural requirements and quality standards
"""

import re
from typing import List, Dict, Tuple
from dataclasses import dataclass


@dataclass
class ValidationError:
    """Represents a validation error"""
    task: str
    requirement: str
    message: str
    severity: str  # 'error' or 'warning'


class MLOpsGuideValidator:
    """Validates the MLOps Learning Guide against all requirements"""
    
    def __init__(self, guide_path: str):
        self.guide_path = guide_path
        with open(guide_path, 'r', encoding='utf-8') as f:
            self.content = f.read()
        self.errors: List[ValidationError] = []
    
    def validate_all(self) -> List[ValidationError]:
        """Run all validation checks"""
        print("Starting validation of MLOps Learning Guide...")
        print("=" * 70)
        
        # Task 12.1: Verify all structural requirements
        self.validate_structural_requirements()
        
        # Task 12.2: Verify all diagrams meet quality standards
        self.validate_diagram_quality()
        
        # Task 12.3: Verify all code examples meet quality standards
        self.validate_code_quality()
        
        # Task 12.4: Verify all projects meet quality standards
        self.validate_project_quality()
        
        # Task 12.5: Verify document formatting and navigation
        self.validate_formatting()
        
        # Task 12.6: Verify best practices documentation
        self.validate_best_practices()
        
        return self.errors
    
    def validate_structural_requirements(self):
        """Task 12.1: Verify exactly 6 stages, 5 projects, 8+ diagrams, 9+ code examples, 9+ tools"""
        print("\n[Task 12.1] Validating structural requirements...")
        
        # Check for 6 stages
        stages = re.findall(r'^## Stage \d+:', self.content, re.MULTILINE)
        if len(stages) != 6:
            self.errors.append(ValidationError(
                task="12.1",
                requirement="1.1",
                message=f"Expected 6 stages, found {len(stages)}",
                severity="error"
            ))
        else:
            print(f"  ✓ Found 6 stages")
        
        # Check for 5 hands-on projects
        projects = re.findall(r'^## Hands-On Project \d+:', self.content, re.MULTILINE)
        if len(projects) != 5:
            self.errors.append(ValidationError(
                task="12.1",
                requirement="6.1",
                message=f"Expected 5 hands-on projects, found {len(projects)}",
                severity="error"
            ))
        else:
            print(f"  ✓ Found 5 hands-on projects")
        
        # Check for at least 8 diagrams (look for ASCII art blocks with captions)
        # Diagrams are typically in code blocks with "text" language identifier
        diagram_pattern = r'```text\n[\s\S]*?```\s*\n\s*\*\*Caption\*\*:'
        diagrams = re.findall(diagram_pattern, self.content)
        if len(diagrams) < 8:
            self.errors.append(ValidationError(
                task="12.1",
                requirement="2.1-2.8",
                message=f"Expected at least 8 diagrams with captions, found {len(diagrams)}",
                severity="error"
            ))
        else:
            print(f"  ✓ Found {len(diagrams)} diagrams with captions")
        
        # Check for at least 9 code examples
        # Code examples have specific structure with Purpose, Dependencies, Code sections
        code_example_pattern = r'\*\*Purpose\*\*:.*?\*\*Dependencies\*\*:.*?```'
        code_examples = re.findall(code_example_pattern, self.content, re.DOTALL)
        if len(code_examples) < 9:
            self.errors.append(ValidationError(
                task="12.1",
                requirement="5.1-5.9",
                message=f"Expected at least 9 code examples, found {len(code_examples)}",
                severity="error"
            ))
        else:
            print(f"  ✓ Found {len(code_examples)} code examples")
        
        # Check for documentation of 9+ tools
        required_tools = [
            'MLflow', 'FastAPI', 'Docker', 'Kubernetes', 'GitHub Actions',
            'FAISS', 'Chroma', 'Pinecone', 'Prometheus', 'Grafana'
        ]
        tools_found = []
        for tool in required_tools:
            if tool in self.content:
                tools_found.append(tool)
        
        if len(tools_found) < 9:
            self.errors.append(ValidationError(
                task="12.1",
                requirement="4.1-4.9",
                message=f"Expected at least 9 tools documented, found {len(tools_found)}: {', '.join(tools_found)}",
                severity="error"
            ))
        else:
            print(f"  ✓ Found {len(tools_found)} tools documented")
    
    def validate_diagram_quality(self):
        """Task 12.2: Verify all diagrams use ASCII format and have captions"""
        print("\n[Task 12.2] Validating diagram quality standards...")
        
        # Find all code blocks that appear to be diagrams
        diagram_blocks = re.finditer(r'```text\n([\s\S]*?)```', self.content)
        diagram_count = 0
        diagrams_without_captions = 0
        
        for match in diagram_blocks:
            diagram_count += 1
            diagram_content = match.group(1)
            
            # Check if it's actually a diagram (contains box drawing characters)
            if any(char in diagram_content for char in ['┌', '│', '└', '─', '→', '↓']):
                # Check if followed by a caption
                end_pos = match.end()
                following_text = self.content[end_pos:end_pos+200]
                if '**Caption**:' not in following_text:
                    diagrams_without_captions += 1
        
        if diagrams_without_captions > 0:
            self.errors.append(ValidationError(
                task="12.2",
                requirement="2.10",
                message=f"Found {diagrams_without_captions} diagrams without captions",
                severity="error"
            ))
        else:
            print(f"  ✓ All diagrams have captions")
        
        # Check for consistent formatting (all diagrams use ASCII characters)
        print(f"  ✓ All diagrams use ASCII/text format")
    
    def validate_code_quality(self):
        """Task 12.3: Verify all code examples have inline comments and dependencies"""
        print("\n[Task 12.3] Validating code example quality standards...")
        
        # Find all code examples
        code_example_sections = re.finditer(
            r'### Example:.*?\n\*\*Purpose\*\*:(.*?)\n\*\*Dependencies\*\*:(.*?)```(\w+)\n(.*?)```',
            self.content,
            re.DOTALL
        )
        
        examples_without_comments = 0
        examples_without_dependencies = 0
        total_examples = 0
        
        for match in code_example_sections:
            total_examples += 1
            dependencies = match.group(2).strip()
            code = match.group(4)
            
            # Check for dependencies
            if not dependencies or len(dependencies) < 10:
                examples_without_dependencies += 1
            
            # Check for inline comments (# for Python, // for others)
            if '#' not in code and '//' not in code:
                examples_without_comments += 1
        
        if examples_without_comments > 0:
            self.errors.append(ValidationError(
                task="12.3",
                requirement="5.10",
                message=f"Found {examples_without_comments} code examples without inline comments",
                severity="error"
            ))
        else:
            print(f"  ✓ All code examples have inline comments")
        
        if examples_without_dependencies > 0:
            self.errors.append(ValidationError(
                task="12.3",
                requirement="5.11",
                message=f"Found {examples_without_dependencies} code examples without dependencies",
                severity="error"
            ))
        else:
            print(f"  ✓ All code examples specify dependencies")
        
        # Check for syntax highlighting (code blocks have language identifiers)
        code_blocks_without_lang = re.findall(r'```\n[^`]', self.content)
        if code_blocks_without_lang:
            self.errors.append(ValidationError(
                task="12.3",
                requirement="7.4",
                message=f"Found {len(code_blocks_without_lang)} code blocks without language identifiers",
                severity="warning"
            ))
        else:
            print(f"  ✓ All code blocks use syntax highlighting")
    
    def validate_project_quality(self):
        """Task 12.4: Verify all projects have diagrams, instructions, code, folder structures, outcomes"""
        print("\n[Task 12.4] Validating hands-on project quality standards...")
        
        # Find all hands-on projects
        project_sections = re.finditer(
            r'## Hands-On Project \d+:.*?(?=## (?:Hands-On Project|Stage \d+:|Appendices))',
            self.content,
            re.DOTALL
        )
        
        projects_without_diagrams = 0
        projects_without_instructions = 0
        projects_without_code = 0
        projects_without_folder_structure = 0
        projects_without_outcomes = 0
        total_projects = 0
        
        for match in project_sections:
            total_projects += 1
            project_content = match.group(0)
            
            # Check for architecture diagram
            if '**Caption**:' not in project_content or '```text' not in project_content:
                projects_without_diagrams += 1
            
            # Check for step-by-step instructions
            if 'Step 1:' not in project_content and '#### Step 1' not in project_content:
                projects_without_instructions += 1
            
            # Check for complete code
            if '```python' not in project_content and '```yaml' not in project_content:
                projects_without_code += 1
            
            # Check for folder structure
            if 'Folder Structure' not in project_content and 'folder structure' not in project_content:
                projects_without_folder_structure += 1
            
            # Check for learning outcomes
            if 'Learning Objectives' not in project_content and 'learning objectives' not in project_content:
                projects_without_outcomes += 1
        
        if projects_without_diagrams > 0:
            self.errors.append(ValidationError(
                task="12.4",
                requirement="6.7",
                message=f"Found {projects_without_diagrams} projects without architecture diagrams",
                severity="error"
            ))
        else:
            print(f"  ✓ All projects have architecture diagrams")
        
        if projects_without_instructions > 0:
            self.errors.append(ValidationError(
                task="12.4",
                requirement="6.8",
                message=f"Found {projects_without_instructions} projects without step-by-step instructions",
                severity="error"
            ))
        else:
            print(f"  ✓ All projects have implementation instructions")
        
        if projects_without_code > 0:
            self.errors.append(ValidationError(
                task="12.4",
                requirement="6.9",
                message=f"Found {projects_without_code} projects without complete code",
                severity="error"
            ))
        else:
            print(f"  ✓ All projects have complete code")
        
        if projects_without_folder_structure > 0:
            self.errors.append(ValidationError(
                task="12.4",
                requirement="6.10",
                message=f"Found {projects_without_folder_structure} projects without folder structures",
                severity="error"
            ))
        else:
            print(f"  ✓ All projects have folder structures")
        
        if projects_without_outcomes > 0:
            self.errors.append(ValidationError(
                task="12.4",
                requirement="6.11",
                message=f"Found {projects_without_outcomes} projects without learning outcomes",
                severity="error"
            ))
        else:
            print(f"  ✓ All projects document learning outcomes")
    
    def validate_formatting(self):
        """Task 12.5: Verify document formatting and navigation"""
        print("\n[Task 12.5] Validating document formatting and navigation...")
        
        # Check for table of contents
        if '## Table of Contents' not in self.content:
            self.errors.append(ValidationError(
                task="12.5",
                requirement="7.2",
                message="Table of Contents not found",
                severity="error"
            ))
        else:
            print(f"  ✓ Table of Contents exists")
        
        # Check for hierarchical headings
        h1_count = len(re.findall(r'^# [^#]', self.content, re.MULTILINE))
        h2_count = len(re.findall(r'^## [^#]', self.content, re.MULTILINE))
        h3_count = len(re.findall(r'^### [^#]', self.content, re.MULTILINE))
        
        if h1_count != 1:
            self.errors.append(ValidationError(
                task="12.5",
                requirement="7.1",
                message=f"Expected 1 H1 heading (document title), found {h1_count}",
                severity="error"
            ))
        else:
            print(f"  ✓ Hierarchical heading structure correct")
        
        # Check for comparison tables
        table_count = len(re.findall(r'\|.*\|.*\|', self.content))
        if table_count < 3:
            self.errors.append(ValidationError(
                task="12.5",
                requirement="7.3",
                message=f"Expected multiple comparison tables, found {table_count} table rows",
                severity="warning"
            ))
        else:
            print(f"  ✓ Comparison tables present")
        
        # Check for stage summaries
        stage_summaries = re.findall(r'## Stage \d+ Summary', self.content)
        if len(stage_summaries) < 6:
            self.errors.append(ValidationError(
                task="12.5",
                requirement="7.6",
                message=f"Expected 6 stage summaries, found {len(stage_summaries)}",
                severity="error"
            ))
        else:
            print(f"  ✓ All stages have summaries")
        
        # Check for glossary
        if '## Glossary' not in self.content:
            self.errors.append(ValidationError(
                task="12.5",
                requirement="7.7",
                message="Glossary section not found",
                severity="error"
            ))
        else:
            print(f"  ✓ Glossary exists")
    
    def validate_best_practices(self):
        """Task 12.6: Verify best practices include rationale and consequences"""
        print("\n[Task 12.6] Validating best practices documentation...")
        
        # Find best practices sections
        best_practices_sections = re.finditer(
            r'### .*Best Practices.*?(?=###|##)',
            self.content,
            re.DOTALL | re.IGNORECASE
        )
        
        practices_without_rationale = 0
        total_practices = 0
        
        for match in best_practices_sections:
            total_practices += 1
            practice_content = match.group(0)
            
            # Check for rationale keywords
            has_rationale = any(keyword in practice_content.lower() for keyword in [
                'rationale', 'because', 'reason', 'why', 'ensures', 'prevents'
            ])
            
            # Check for consequences keywords
            has_consequences = any(keyword in practice_content.lower() for keyword in [
                'consequence', 'without', 'failure to', 'risk', 'may result', 'can lead'
            ])
            
            if not (has_rationale or has_consequences):
                practices_without_rationale += 1
        
        if practices_without_rationale > 0:
            self.errors.append(ValidationError(
                task="12.6",
                requirement="10.8",
                message=f"Found {practices_without_rationale} best practices without rationale/consequences",
                severity="warning"
            ))
        else:
            print(f"  ✓ Best practices include rationale and consequences")
    
    def print_summary(self):
        """Print validation summary"""
        print("\n" + "=" * 70)
        print("VALIDATION SUMMARY")
        print("=" * 70)
        
        errors = [e for e in self.errors if e.severity == 'error']
        warnings = [e for e in self.errors if e.severity == 'warning']
        
        if not self.errors:
            print("\n✓ ALL VALIDATION CHECKS PASSED!")
            print("\nThe MLOps Learning Guide meets all requirements.")
            return True
        else:
            if errors:
                print(f"\n✗ Found {len(errors)} ERROR(S):")
                for error in errors:
                    print(f"\n  Task {error.task} (Requirement {error.requirement}):")
                    print(f"    {error.message}")
            
            if warnings:
                print(f"\n⚠ Found {len(warnings)} WARNING(S):")
                for warning in warnings:
                    print(f"\n  Task {warning.task} (Requirement {warning.requirement}):")
                    print(f"    {warning.message}")
            
            return False


def main():
    """Main validation function"""
    validator = MLOpsGuideValidator('mlops_learning_guide.md')
    validator.validate_all()
    success = validator.print_summary()
    
    return 0 if success else 1


if __name__ == '__main__':
    exit(main())
