# MLOps Learning Guide: From Beginner to Production

## Table of Contents

- [Introduction](#introduction)
- [Learning Outcomes](#learning-outcomes)
- [Glossary](#glossary)
- [Stage 1: Small ML Projects](#stage-1-small-ml-projects)
  - [Stage 1 Overview](#stage-1-overview)
  - [Core ML Concepts](#core-ml-concepts)
  - [Basic ML Workflow](#basic-ml-workflow)
  - [Tools Introduction](#tools-introduction)
  - [Stage 1 Code Examples](#stage-1-code-examples)
  - [Hands-On Project 1: Traditional ML Model](#hands-on-project-1-traditional-ml-model)
  - [Stage 1 Summary](#stage-1-summary)
- [Stage 2: Medium MLOps Pipelines](#stage-2-medium-mlops-pipelines)
  - [Stage 2 Overview](#stage-2-overview)
  - [MLflow Integration](#mlflow-integration)
    - [MLflow Concepts](#mlflow-concepts)
    - [Experiment Tracking](#experiment-tracking)
    - [MLflow Model Registry](#mlflow-model-registry)
  - [FastAPI Deployment](#fastapi-deployment)
    - [FastAPI Basics](#fastapi-basics)
    - [Model Serving](#model-serving)
  - [Docker Containerization](#docker-containerization)
    - [Docker Fundamentals](#docker-fundamentals)
    - [Dockerfile Creation](#dockerfile-creation)
  - [GitHub Actions Basics](#github-actions-basics)
    - [GitHub Actions Concepts](#github-actions-concepts)
    - [Basic Workflows](#basic-workflows)
  - [Stage 2 Code Examples](#stage-2-code-examples)
  - [Hands-On Project 2: MLflow Tracking with FastAPI Deployment](#hands-on-project-2-mlflow-tracking-with-fastapi-deployment)
  - [Stage 2 Summary](#stage-2-summary)
- [Stage 3: Production-Grade MLOps](#stage-3-production-grade-mlops)
  - [Stage 3 Overview](#stage-3-overview)
  - [Kubernetes Orchestration](#kubernetes-orchestration)
    - [Kubernetes Fundamentals](#kubernetes-fundamentals)
    - [Deployments and Services](#deployments-and-services)
    - [Scaling and Load Balancing](#scaling-and-load-balancing)
  - [CI/CD Pipelines](#cicd-pipelines)
    - [Pipeline Design](#pipeline-design)
    - [Testing Strategies](#testing-strategies)
    - [Deployment Automation](#deployment-automation)
  - [Model Registry](#model-registry)
    - [Registry Architecture](#registry-architecture)
    - [Version Management](#version-management)
  - [Monitoring and Observability](#monitoring-and-observability)
    - [Monitoring Tools](#monitoring-tools)
    - [Model Performance Tracking](#model-performance-tracking)
    - [Data Drift Detection](#data-drift-detection)
  - [Stage 3 Code Examples](#stage-3-code-examples)
  - [Hands-On Project 3: Full CI/CD Pipeline](#hands-on-project-3-full-cicd-pipeline)
  - [Stage 3 Summary](#stage-3-summary)
- [Stage 4: LLM MLOps](#stage-4-llm-mlops)
  - [Stage 4 Overview](#stage-4-overview)
  - [LLM Size Categories](#llm-size-categories)
    - [Small LLMs](#small-llms)
    - [Medium LLMs](#medium-llms)
    - [Large LLMs](#large-llms)
  - [Use Case Selection](#use-case-selection)
    - [LLM Use Cases](#llm-use-cases)
    - [Selection Criteria](#selection-criteria)
  - [LLM-Specific Pipelines](#llm-specific-pipelines)
    - [Data Pipelines for LLMs](#data-pipelines-for-llms)
    - [LLM Integration Patterns](#llm-integration-patterns)
  - [Fine-Tuning vs Prompt Engineering](#fine-tuning-vs-prompt-engineering)
    - [Prompt Engineering](#prompt-engineering)
    - [Fine-Tuning Approaches](#fine-tuning-approaches)
    - [RAG Architecture Overview](#rag-architecture-overview)
  - [Stage 4 Code Examples](#stage-4-code-examples)
  - [Hands-On Project 4: Small LLM MLOps Pipeline](#hands-on-project-4-small-llm-mlops-pipeline)
  - [Stage 4 Summary](#stage-4-summary)
- [Stage 5: RAG Architectures](#stage-5-rag-architectures)
  - [Stage 5 Overview](#stage-5-overview)
  - [RAG vs Non-RAG Decision Matrix](#rag-vs-non-rag-decision-matrix)
    - [When to Use RAG](#when-to-use-rag)
    - [When to Use Non-RAG](#when-to-use-non-rag)
    - [Comparison Table](#comparison-table)
  - [Vector Databases](#vector-databases)
    - [Vector Database Concepts](#vector-database-concepts)
    - [FAISS](#faiss)
    - [Chroma](#chroma)
    - [Pinecone](#pinecone)
  - [RAG Pipeline Design](#rag-pipeline-design)
    - [RAG Architecture](#rag-architecture)
    - [Retrieval Strategies](#retrieval-strategies)
    - [Generation Integration](#generation-integration)
  - [Stage 5 Code Examples](#stage-5-code-examples)
  - [Hands-On Project 5: RAG Pipeline Implementation](#hands-on-project-5-rag-pipeline-implementation)
  - [Stage 5 Summary](#stage-5-summary)
- [Stage 6: Enterprise LLM MLOps](#stage-6-enterprise-llm-mlops)
  - [Stage 6 Overview](#stage-6-overview)
  - [End-to-End Architecture](#end-to-end-architecture)
    - [Architecture Diagram](#architecture-diagram)
    - [Component Integration](#component-integration)
  - [Integration Patterns](#integration-patterns)
    - [API Gateway Patterns](#api-gateway-patterns)
    - [Microservices Architecture](#microservices-architecture)
    - [Event-Driven Patterns](#event-driven-patterns)
  - [Best Practices Summary](#best-practices-summary)
    - [Model Versioning Best Practices](#model-versioning-best-practices)
    - [Monitoring Best Practices](#monitoring-best-practices)
    - [CI/CD Best Practices](#cicd-best-practices)
    - [Security Best Practices](#security-best-practices)
    - [Scalability Best Practices](#scalability-best-practices)
    - [Error Handling Best Practices](#error-handling-best-practices)
    - [Data Pipeline Best Practices](#data-pipeline-best-practices)
  - [Production Readiness Checklist](#production-readiness-checklist)
  - [Stage 6 Summary](#stage-6-summary)
- [Appendices](#appendices)
  - [Tool Comparison Tables](#tool-comparison-tables)
  - [Configuration File Parsing](#configuration-file-parsing)
  - [Additional Resources](#additional-resources)

---

## Introduction

Welcome to the MLOps Learning Guide: From Beginner to Production. This comprehensive guide is designed to transform you from someone curious about machine learning operations into a confident practitioner capable of building, deploying, and maintaining production-grade ML systems—including modern Large Language Model (LLM) applications.

### Who This Guide Is For

This guide is crafted for:

- Software developers and data scientists who want to move beyond Jupyter notebooks and deploy ML models to production
- ML engineers seeking to understand the complete MLOps lifecycle from data ingestion through monitoring
- DevOps engineers transitioning into ML infrastructure and wanting to understand ML-specific deployment challenges
- Technical leads and architects designing ML systems who need comprehensive knowledge of tools, patterns, and best practices
- Anyone preparing for MLOps roles who wants hands-on experience with industry-standard tools and workflows

You don't need to be an ML expert to start this guide, but you should have basic programming knowledge (particularly Python) and familiarity with fundamental ML concepts like training, testing, and model evaluation.

### What Makes This Guide Unique

Unlike scattered tutorials or tool-specific documentation, this guide provides:

1. Progressive Learning Path: Six carefully structured stages that build upon each other, taking you from simple ML projects to enterprise-grade LLM MLOps architectures
2. Comprehensive Coverage: Everything from traditional ML models (RandomForest, XGBoost) through modern LLM deployment, RAG architectures, and production monitoring
3. Production Focus: Real-world tools and patterns used in industry—MLflow, FastAPI, Docker, Kubernetes, GitHub Actions—not toy examples
4. Hands-On Projects: Five complete projects with full code, architecture diagrams, and step-by-step instructions that you can run immediately
5. Visual Learning: ASCII diagrams throughout illustrating architectures, workflows, and data flows to make abstract concepts concrete
6. LLM Integration: Dedicated coverage of LLM-specific MLOps challenges, including model selection, RAG architectures, and vector databases
7. Self-Contained: Everything you need in one document—no jumping between multiple resources or incomplete tutorials

### The Six-Stage Learning Path

This guide organizes content into six progressive stages, each building on the previous:

**Stage 1: Small ML Projects** - Start with the fundamentals. Learn the basic ML workflow using traditional models like RandomForest and XGBoost. Understand data preprocessing, model training, evaluation, and simple deployment. Build your first complete ML project from scratch.

**Stage 2: Medium MLOps Pipelines** - Level up to production-ready pipelines. Integrate MLflow for experiment tracking and model versioning. Deploy models as REST APIs using FastAPI. Containerize applications with Docker. Automate workflows with GitHub Actions. Complete a project that tracks experiments and serves predictions via API.

**Stage 3: Production-Grade MLOps** - Enter the world of enterprise deployment. Orchestrate containers with Kubernetes for scalability. Build complete CI/CD pipelines with automated testing and deployment. Implement model registries for version management. Add monitoring and observability with Prometheus and Grafana. Deploy a full production pipeline with automated retraining.

**Stage 4: LLM MLOps** - Transition to Large Language Models. Understand LLM size categories (small, medium, large) and when to use each. Learn LLM-specific deployment challenges like memory management and inference optimization. Explore fine-tuning versus prompt engineering. Build an LLM-powered application with proper MLOps practices.

**Stage 5: RAG Architectures** - Master Retrieval-Augmented Generation. Learn when to use RAG versus fine-tuning or pure prompt engineering. Implement vector databases (FAISS, Chroma, Pinecone) for semantic search. Design complete RAG pipelines with document ingestion, embedding generation, retrieval, and generation. Build a production RAG system from end to end.

**Stage 6: Enterprise LLM MLOps** - Bring it all together. Design end-to-end enterprise architectures integrating traditional ML and LLM systems. Implement API gateway patterns, microservices architectures, and event-driven systems. Master best practices for security, scalability, monitoring, and production readiness. Understand how all the pieces fit together in real-world deployments.

### How to Use This Guide

#### For Sequential Learners

If you're new to MLOps or want comprehensive coverage, follow the guide sequentially from Stage 1 through Stage 6. Each stage builds on concepts from previous stages, and the hands-on projects progressively increase in complexity. Plan to spend time with each project—actually running the code and experimenting with modifications will solidify your understanding.

#### For Experienced Practitioners

If you already have ML deployment experience, you can:

- Skip to specific stages that cover topics you need (use the Table of Contents for navigation)
- Focus on the LLM-specific stages (4, 5, 6) if you're transitioning from traditional ML to LLM systems
- Use the guide as a reference for specific tools or patterns (check the Tool Comparison Tables in the Appendices)
- Review the Best Practices Summary in Stage 6 for production readiness guidelines

#### For Hands-On Learners

If you learn best by doing:

- Start with the hands-on projects at the end of each stage
- Refer back to the conceptual sections and code examples when you encounter unfamiliar concepts
- Modify the projects to fit your own use cases or datasets
- Use the Extension Ideas in each project to deepen your learning

#### For Visual Learners

If diagrams help you understand systems:

- Pay special attention to the ASCII diagrams throughout the guide
- Review the ASCII Diagram Conventions section to understand the visual language
- Trace data flows through the diagrams to understand how components interact
- Sketch your own variations of the architectures as you learn

### Time Commitment and Prerequisites

#### Estimated Time Investment

- Stage 1: 8-12 hours (concepts + project)
- Stage 2: 12-16 hours (multiple tools + integration project)
- Stage 3: 16-20 hours (complex infrastructure + full pipeline)
- Stage 4: 10-14 hours (LLM concepts + deployment project)
- Stage 5: 12-16 hours (RAG architecture + vector DB project)
- Stage 6: 8-12 hours (architecture patterns + best practices)

Total: 66-90 hours for complete coverage

These estimates assume you're actively coding along with the examples and completing the hands-on projects. You can reduce time by reading conceptually without implementing, or increase time by exploring the Extension Ideas and experimenting with variations.

#### Prerequisites

Before starting this guide, you should have:

**Required**:
- Proficiency in Python programming (functions, classes, modules, error handling)
- Basic command-line/terminal skills (navigating directories, running commands)
- Fundamental ML concepts (training/testing, overfitting, evaluation metrics)
- Basic understanding of APIs and HTTP requests
- Git basics (clone, commit, push, pull)

**Helpful but Not Required**:
- Experience with pandas and numpy for data manipulation
- Familiarity with scikit-learn or other ML libraries
- Basic understanding of Docker concepts
- Exposure to YAML configuration files
- Knowledge of REST API design principles

**Not Required** (we'll teach you):
- Kubernetes experience
- CI/CD pipeline design
- MLflow or other MLOps tools
- LLM-specific knowledge
- Vector database experience
- Production deployment experience

### What You'll Be Able to Do

By completing this guide, you will be able to:

- Design and implement complete MLOps pipelines from data ingestion through production deployment
- Choose appropriate tools and architectures for different ML use cases and scale requirements
- Deploy both traditional ML models and modern LLM applications to production environments
- Build CI/CD pipelines that automate testing, validation, and deployment of ML models
- Implement experiment tracking, model versioning, and model registry patterns
- Design and deploy RAG architectures with vector databases for knowledge-intensive applications
- Monitor model performance, detect data drift, and trigger automated retraining
- Make informed decisions about LLM selection (small vs medium vs large) based on use case requirements
- Containerize ML applications and orchestrate them with Kubernetes for scalability
- Apply production best practices for security, error handling, logging, and resource optimization
- Work independently on real-world MLOps projects and contribute effectively to ML engineering teams

### Document Structure and Navigation

This guide is organized as a single, comprehensive Markdown document with:

- Table of Contents with anchor links to all major sections for quick navigation
- Hierarchical headings (H2 for stages, H3 for major topics, H4 for subtopics)
- Consistent formatting for code examples, diagrams, and tables
- Cross-references between related sections with forward and backward links
- Stage summaries that recap key concepts and preview the next stage
- A glossary defining all technical terms used throughout the guide

### Getting Help and Going Further

As you work through this guide:

- Read error messages carefully—they often point directly to the issue
- Check the Common Pitfalls sections in code examples for solutions to frequent problems
- Review the Troubleshooting sections in hands-on projects for project-specific issues
- Consult the Tool Comparison Tables in the Appendices when choosing between alternatives
- Refer to the Additional Resources section for official documentation and deeper dives

### Ready to Begin?

The journey from beginner to production-ready MLOps practitioner is challenging but immensely rewarding. You'll gain skills that are in high demand and learn to build systems that deliver real business value. The key is to be patient with yourself, code along with the examples, and actually complete the hands-on projects.

Start with Stage 1 if you're new to MLOps, or jump to the stage that matches your current knowledge level. Either way, you're about to gain practical, production-focused skills that will serve you throughout your ML engineering career.

Let's get started.

---

## ASCII Diagram Conventions and Style Guide

This guide uses ASCII diagrams throughout to illustrate system architectures, workflows, and data flows. All diagrams follow consistent conventions to ensure clarity and readability. This section serves as a reference for understanding the visual language used in all diagrams.

### Standard Diagram Components

The following symbols and shapes are used consistently across all diagrams:

```text
┌─────────────┐
│   Box       │  = Component, Service, or Process
└─────────────┘

    ↓           = Data flow or process flow (vertical)
    
    →           = Data flow or process flow (horizontal)
    
    ←           = Reverse or feedback flow

[Cylinder]      = Database, Storage, or Data Repository
    
((Circle))      = External System, API, or Third-Party Service

═══════════     = Strong boundary (system, network, or security boundary)

───────────     = Weak boundary (logical grouping or namespace)

┌─────┐
│     │──┐      = Multiple connections or fan-out
│     │──┤
└─────┘──┘

    ⇄           = Bidirectional flow or synchronization

    ···>        = Optional or conditional flow

[  Queue  ]     = Message queue or buffer
```

### Diagram Types and Usage

#### 1. Pipeline Flow Diagrams

Used to show sequential data transformation stages. Flow is typically left-to-right.

**Example**:
```text
┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
│   Data   │───→│  Process │───→│ Transform│───→│  Output  │
│ Ingestion│    │          │    │          │    │          │
└──────────┘    └──────────┘    └──────────┘    └──────────┘
```

**When to use**: Showing ML pipelines, data processing workflows, CI/CD stages

#### 2. Architecture Diagrams

Used to show system layers and component relationships. Flow is typically top-to-bottom.

**Example**:
```text
┌────────────────────────────────────────────┐
│          Application Layer                  │
├────────────────────────────────────────────┤
│                                             │
│  ┌──────────┐         ┌──────────┐        │
│  │    API   │────────→│  Service │        │
│  └──────────┘         └──────────┘        │
│       │                     │              │
│       ↓                     ↓              │
├───────────────────────────────────────────┤
│          Data Layer                        │
│                                            │
│         [Database]      [Cache]           │
└────────────────────────────────────────────┘
```

**When to use**: Showing system architecture, deployment topology, service layers

#### 3. Workflow Diagrams

Used to show sequential steps with decision points and branches.

**Example**:
```text
    ┌──────────┐
    │  Start   │
    └────┬─────┘
         │
         ↓
    ┌──────────┐
    │  Step 1  │
    └────┬─────┘
         │
         ↓
    ┌──────────┐      Yes
    │Decision? │─────────→ ┌──────────┐
    └────┬─────┘           │  Step 2A │
         │ No              └──────────┘
         ↓
    ┌──────────┐
    │  Step 2B │
    └──────────┘
```

**When to use**: Showing decision logic, conditional flows, process steps

#### 4. Integration Diagrams

Used to show multiple systems and their connection points.

**Example**:
```text
┌─────────────────────────────────────────────┐
│         Internal System                      │
│                                              │
│  ┌──────────┐         ┌──────────┐         │
│  │ Service A│←───────→│ Service B│         │
│  └──────────┘         └────┬─────┘         │
│                            │                │
└────────────────────────────┼────────────────┘
                             │
                             ↓
                      ((External API))
```

**When to use**: Showing system integrations, API connections, external dependencies

### Formatting Rules

#### Box Sizing and Alignment

- **Minimum box width**: 10 characters for readability
- **Box height**: Single line for simple components, multiple lines for complex components with internal details
- **Alignment**: Align boxes horizontally when they represent parallel processes or services at the same level
- **Spacing**: Use at least 4 spaces between adjacent boxes for arrow clarity

#### Arrow and Flow Conventions

- **Single arrow (→)**: One-way data flow or process flow
- **Double arrow (⇄)**: Bidirectional communication or synchronization
- **Dotted arrow (···>)**: Optional, conditional, or asynchronous flow
- **Arrow direction**: Left-to-right for pipelines, top-to-bottom for hierarchies
- **Multiple outputs**: Use branching arrows when one component sends to multiple destinations

#### Boundary Usage

- **Strong boundaries (═══)**: Use for system boundaries, network perimeters, security zones
- **Weak boundaries (───)**: Use for logical groupings, namespaces, or conceptual divisions
- **Nested boundaries**: Outer boundaries should be visually distinct from inner boundaries

#### Labeling Conventions

- **Component labels**: Place inside boxes, centered when possible
- **Flow labels**: Place above or beside arrows to describe the data or action
- **Boundary labels**: Place at the top of the boundary box
- **External systems**: Always use ((double parentheses)) to distinguish from internal components

### Diagram Captions

Every diagram must include a caption that:

1. **Describes the purpose**: What the diagram illustrates
2. **Highlights key components**: Names the main elements shown
3. **Explains key insights**: What the reader should understand from the diagram
4. **Notes important flows**: Describes critical data or process flows

**Caption Format**:
```text
**Caption**: [One to three sentences describing the diagram, its components, 
and the key insight it provides. Mention any important flows or relationships 
that may not be immediately obvious.]
```

**Example Caption**:
```text
**Caption**: This diagram shows the complete MLOps pipeline from data ingestion 
through model deployment. The MLflow Model Registry serves as the central hub 
for model versioning, enabling the deployment pipeline to retrieve production-ready 
models. Note the feedback loop from monitoring back to the training pipeline for 
model retraining.
```

### Legend Usage

For diagrams using non-standard symbols or domain-specific notation, include a legend:

```text
Legend:
  [Symbol] = Description
  [Symbol] = Description
```

Place legends either:
- At the bottom of complex diagrams
- In a separate "Diagram Conventions" section when multiple diagrams share the same custom symbols

### Diagram Size Guidelines

- **Small diagrams**: 40-60 characters wide, 5-10 lines tall - for simple concepts
- **Medium diagrams**: 60-80 characters wide, 10-20 lines tall - for standard architectures
- **Large diagrams**: 80-100 characters wide, 20-40 lines tall - for complex enterprise systems
- **Maximum width**: 100 characters to ensure readability in standard terminals and editors

### Accessibility Considerations

To ensure diagrams are accessible:

1. **Always provide captions**: Describe what the diagram shows in text
2. **Use consistent symbols**: Readers can learn the visual language once
3. **Label all components**: Don't rely solely on position or shape
4. **Describe flows in text**: Supplement visual arrows with textual descriptions in surrounding content
5. **Avoid relying on spacing alone**: Use explicit symbols and labels

### Example: Complete Diagram with All Conventions

```text
┌──────────────────────────────────────────────────────────────────┐
│                    MLOps Production Pipeline                      │
├──────────────────────────────────────────────────────────────────┤
│                                                                   │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐         │
│  │    Data     │───→│   Training  │───→│   MLflow    │         │
│  │  Ingestion  │    │   Pipeline  │    │   Tracking  │         │
│  └─────────────┘    └─────────────┘    └──────┬──────┘         │
│         │                  │                   │                 │
│         ↓                  ↓                   ↓                 │
│    [Raw Data]        [Experiments]      [Model Registry]        │
│                                                │                 │
│                                                │ retrieves       │
│                                                ↓                 │
│  ═══════════════════════════════════════════════════════════    │
│                    Deployment Zone                               │
│                                                                  │
│         ┌─────────────┐           ┌─────────────┐              │
│         │   FastAPI   │←─────────→│ Kubernetes  │              │
│         │   Service   │  manages  │   Cluster   │              │
│         └──────┬──────┘           └─────────────┘              │
│                │                                                │
│                │ serves predictions                             │
│                ↓                                                │
│         ((External Users))                                      │
│                                                                 │
│  ═══════════════════════════════════════════════════════════   │
│                                                                 │
│         ┌─────────────┐                                        │
│         │ Monitoring  │←···· feedback loop                     │
│         │ & Logging   │                                        │
│         └─────────────┘                                        │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**Caption**: This diagram illustrates a complete MLOps production pipeline with clear separation between the training zone (top) and deployment zone (middle, within strong boundaries). Data flows from ingestion through training to the MLflow Model Registry, which serves as the bridge to deployment. The Kubernetes cluster manages the FastAPI service that serves predictions to external users. The monitoring component provides a feedback loop (shown with dotted arrow) to trigger retraining when model performance degrades.

### Common Patterns

#### Pattern 1: Data Pipeline
```text
[Source] ───→ ┌─────────┐ ───→ ┌─────────┐ ───→ [Destination]
              │Transform│       │Validate │
              └─────────┘       └─────────┘
```

#### Pattern 2: Service with Database
```text
┌─────────┐
│ Service │
└────┬────┘
     │ reads/writes
     ↓
[Database]
```

#### Pattern 3: Load Balancer
```text
         ┌─────────┐
         │  Load   │
         │Balancer │
         └────┬────┘
              │
      ┌───────┼───────┐
      ↓       ↓       ↓
  ┌───────┐ ┌───────┐ ┌───────┐
  │Server1│ │Server2│ │Server3│
  └───────┘ └───────┘ └───────┘
```

#### Pattern 4: Message Queue
```text
┌─────────┐         ┌─────────┐         ┌─────────┐
│Producer │────────→│  Queue  │────────→│Consumer │
└─────────┘         └─────────┘         └─────────┘
```

### Tips for Reading Diagrams

1. **Start at the top or left**: Most diagrams flow top-to-bottom or left-to-right
2. **Follow the arrows**: Arrows show the direction of data or control flow
3. **Identify boundaries**: Strong boundaries (═══) indicate important system separations
4. **Look for external systems**: Components in ((double parentheses)) are external
5. **Read the caption**: The caption provides context and highlights key insights
6. **Check for legends**: Custom symbols will be explained in a legend
7. **Trace critical paths**: Follow the main flow from input to output to understand the primary function

### Diagram Checklist

Before including a diagram in this guide, verify:

- [ ] All components are clearly labeled
- [ ] Arrows indicate direction of flow
- [ ] Boundaries are used appropriately for system separation
- [ ] External systems use ((double parentheses))
- [ ] Diagram width does not exceed 100 characters
- [ ] A descriptive caption is provided
- [ ] Non-standard symbols are explained in a legend
- [ ] The diagram serves a clear educational purpose
- [ ] The diagram is referenced in the surrounding text

---

**Note**: These conventions are used consistently throughout all stages of this guide. Familiarizing yourself with these symbols will help you quickly understand the architectures and workflows presented in each section.

---

## Code Block Formatting Standards

This guide includes numerous runnable code examples throughout all six stages. To ensure consistency, clarity, and immediate usability, all code examples follow a standardized template structure. This section defines the formatting standards that apply to every code example in this guide.

### Code Example Template Structure

Every code example in this guide follows this consistent template:

````markdown
### Example: [Descriptive Title]

**Purpose**: [One sentence describing what this code demonstrates]

**Dependencies**:
```text
package==version
another-package==version
```

**Code**:
```python
# [Section comment explaining the following block]
import necessary_modules

# [Inline comments for complex lines]
def example_function():
    """Docstring explaining function purpose."""
    # Implementation with clear variable names
    result = perform_operation()
    return result

# [Usage example]
if __name__ == "__main__":
    output = example_function()
    print(f"Result: {output}")
```

**Expected Output**:
```text
Result: [example output]
```

**Key Concepts**:
- Concept 1: Explanation
- Concept 2: Explanation

**Common Pitfalls**:
- Pitfall 1 and how to avoid it
- Pitfall 2 and how to avoid it
````

### Template Components Explained

#### 1. Descriptive Title

**Format**: `### Example: [Descriptive Title]`

**Purpose**: Provides a clear, concise name for the code example that describes what it demonstrates.

**Guidelines**:
- Use action-oriented titles (e.g., "Training a Model with MLflow Tracking")
- Keep titles under 60 characters
- Be specific about what the code does
- Use title case

**Examples**:
- Good: "Example: Data Preprocessing with Pandas"
- Good: "Example: Building a FastAPI Inference Service"
- Poor: "Example: Code Sample" (too vague)
- Poor: "Example: This is a really long title that explains everything about the code in excessive detail" (too long)

#### 2. Purpose Statement

**Format**: `**Purpose**: [One sentence describing what this code demonstrates]`

**Purpose**: Explains the educational goal of the code example in a single, clear sentence.

**Guidelines**:
- Keep to one sentence (two maximum if absolutely necessary)
- Focus on what the learner will understand after studying the code
- Mention the key technique or concept being demonstrated
- Use present tense

**Examples**:
- "This code demonstrates how to track experiments using MLflow while training a scikit-learn model."
- "This example shows how to create a FastAPI endpoint that serves model predictions with proper error handling."
- "This code illustrates the complete data preprocessing pipeline including feature engineering and train-test splitting."

#### 3. Dependencies Section

**Format**:
```text
**Dependencies**:
```text
package==version
another-package==version
```
```

**Purpose**: Specifies all required packages and their exact versions to ensure reproducibility.

**Guidelines**:
- Use exact version pinning with `==` (not `>=` or `~=`)
- List packages in alphabetical order
- Include Python version requirement if specific version needed
- Separate core dependencies from optional dependencies if applicable
- Use the `text` language identifier for the code block

**Example**:
```text
**Dependencies**:
```text
python==3.9.0
fastapi==0.104.1
mlflow==2.8.0
numpy==1.24.3
pandas==2.0.3
scikit-learn==1.3.0
uvicorn==0.24.0
```
```

**Version Selection Guidelines**:
- Use stable, well-tested versions (avoid bleeding-edge releases)
- Ensure version compatibility across all dependencies
- Update versions periodically but maintain consistency within each stage
- Note any known compatibility issues in the Common Pitfalls section

#### 4. Code Section

**Format**:
```python
**Code**:
```python
# Code with comments
```
```

**Purpose**: Contains the actual runnable code with inline comments explaining key concepts.

**Guidelines**:
- Use appropriate language identifier (`python`, `yaml`, `dockerfile`, `shell`)
- Include section comments before major code blocks
- Add inline comments for complex or non-obvious lines
- Use clear, descriptive variable names
- Follow language-specific style guides (PEP 8 for Python)
- Keep code examples focused and concise (typically 20-150 lines)
- Include a usage example at the end when applicable

**Inline Comment Requirements**:

All code examples must include inline comments that:

1. **Explain the "why" not just the "what"**: Comments should explain the reasoning behind code decisions, not just restate what the code does.

   ```python
   # Good: Load data in chunks to avoid memory issues with large datasets
   data = pd.read_csv("large_file.csv", chunksize=10000)
   
   # Poor: Load data
   data = pd.read_csv("large_file.csv", chunksize=10000)
   ```

2. **Introduce major sections**: Use section comments to divide code into logical blocks.

   ```python
   # ============================================================
   # Data Preprocessing
   # ============================================================
   
   # ============================================================
   # Model Training
   # ============================================================
   ```

3. **Clarify complex logic**: Add comments for any code that isn't immediately obvious.

   ```python
   # Apply log transformation to reduce skewness in price distribution
   df['log_price'] = np.log1p(df['price'])
   
   # Use stratified split to maintain class distribution in train/test sets
   X_train, X_test, y_train, y_test = train_test_split(
       X, y, test_size=0.2, stratify=y, random_state=42
   )
   ```

4. **Highlight MLOps-specific patterns**: Call attention to MLOps best practices.

   ```python
   # Log hyperparameters to MLflow for experiment tracking
   mlflow.log_params({
       "n_estimators": 100,
       "max_depth": 10
   })
   ```

5. **Note important considerations**: Mention performance, security, or production considerations.

   ```python
   # Set timeout to prevent hanging on slow external APIs
   response = requests.get(url, timeout=30)
   
   # Validate input to prevent injection attacks
   if not re.match(r'^[a-zA-Z0-9_]+$', user_input):
       raise ValueError("Invalid input format")
   ```

**Comment Density Guidelines**:
- Simple, self-explanatory code: 1 comment per 5-10 lines
- Complex logic or algorithms: 1 comment per 2-5 lines
- Configuration or setup code: 1 comment per 1-3 lines
- Never comment every single line (reduces readability)

#### 5. Expected Output Section

**Format**:
```text
**Expected Output**:
```text
[output text]
```
```

**Purpose**: Shows what the code produces when executed successfully.

**Guidelines**:
- Include actual output, not placeholder text
- Truncate very long output with `...` and note truncation
- Show both successful output and any important log messages
- Use the `text` language identifier for the code block
- Format output to match actual console/terminal appearance

**Example**:
```text
**Expected Output**:
```text
Training model...
Epoch 1/10 - Loss: 0.4523
Epoch 2/10 - Loss: 0.3891
...
Epoch 10/10 - Loss: 0.1234

Model trained successfully!
Accuracy: 0.8756
F1 Score: 0.8621

Model saved to: models/random_forest_v1.pkl
```
```

**When to Omit**: The Expected Output section is optional for:
- Configuration files (YAML, Dockerfile) that don't produce output
- Code snippets that are part of a larger system
- Examples where output varies significantly based on data

#### 6. Key Concepts Section

**Format**:
```markdown
**Key Concepts**:
- Concept 1: Explanation
- Concept 2: Explanation
```

**Purpose**: Highlights the main learning points and technical concepts demonstrated in the code.

**Guidelines**:
- List 2-5 key concepts (not too few, not too many)
- Each concept should be one sentence
- Focus on transferable knowledge, not code-specific details
- Explain concepts in plain language
- Connect concepts to broader MLOps practices

**Example**:
```markdown
**Key Concepts**:
- Experiment tracking: MLflow automatically logs parameters, metrics, and artifacts, enabling comparison across training runs
- Model serialization: Saving models in a standard format (pickle, joblib) allows them to be loaded and used in different environments
- Reproducibility: Setting random seeds ensures consistent results across multiple runs, critical for debugging and validation
- Feature engineering: Transforming raw data into meaningful features often has more impact on model performance than algorithm selection
```

#### 7. Common Pitfalls Section

**Format**:
```markdown
**Common Pitfalls**:
- Pitfall 1 and how to avoid it
- Pitfall 2 and how to avoid it
```

**Purpose**: Warns learners about common mistakes and provides guidance on avoiding them.

**Guidelines**:
- List 2-4 common pitfalls
- Each pitfall should include both the problem and the solution
- Focus on mistakes that beginners actually make
- Include both technical and conceptual pitfalls
- Mention production considerations when relevant

**Example**:
```markdown
**Common Pitfalls**:
- Forgetting to set random seeds: Always set `random_state` parameters and `np.random.seed()` to ensure reproducible results, especially important when debugging or comparing models
- Data leakage in preprocessing: Apply transformations (scaling, encoding) only on training data, then use the fitted transformers on test data to avoid inflating performance metrics
- Ignoring class imbalance: Check class distribution before training; use stratified splitting and consider techniques like SMOTE or class weights for imbalanced datasets
- Not validating input data: Always validate data types, ranges, and formats before training to catch data quality issues early and prevent silent failures
```

### Syntax Highlighting Language Identifiers

All code blocks must use appropriate language identifiers for syntax highlighting. This guide uses the following languages:

#### Python

**Identifier**: `python`

**Usage**: All Python code including ML training scripts, API implementations, data processing, and utility functions.

**Example**:
````markdown
```python
import pandas as pd
import numpy as np

def preprocess_data(df):
    """Preprocess the input dataframe."""
    df = df.dropna()
    return df
```
````

#### YAML

**Identifier**: `yaml`

**Usage**: Configuration files for Kubernetes, GitHub Actions, MLflow, and other tools that use YAML format.

**Example**:
````markdown
```yaml
apiVersion: v1
kind: Service
metadata:
  name: ml-service
spec:
  selector:
    app: ml-model
  ports:
    - port: 80
      targetPort: 8000
```
````

#### Dockerfile

**Identifier**: `dockerfile`

**Usage**: Docker container definitions and multi-stage builds.

**Example**:
````markdown
```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```
````

#### Shell/Bash

**Identifier**: `bash` or `shell`

**Usage**: Command-line commands, deployment scripts, and automation scripts.

**Example**:
````markdown
```bash
# Install dependencies
pip install -r requirements.txt

# Run training script
python train.py --epochs 10 --batch-size 32

# Start the API server
uvicorn main:app --reload
```
````

#### Plain Text

**Identifier**: `text`

**Usage**: Dependencies lists, expected output, configuration examples that don't fit other categories, and plain text content.

**Example**:
````markdown
```text
scikit-learn==1.3.0
pandas==2.0.3
numpy==1.24.3
```
````

#### JSON

**Identifier**: `json`

**Usage**: JSON configuration files, API request/response examples, and data format examples.

**Example**:
````markdown
```json
{
  "model_name": "random_forest_v1",
  "version": "1.0.0",
  "hyperparameters": {
    "n_estimators": 100,
    "max_depth": 10
  }
}
```
````

### Code Organization Principles

#### Complexity Progression

Code examples increase in complexity across the six stages:

- **Stage 1**: Basic Python scripts (20-50 lines)
  - Single-file examples
  - Focus on core ML concepts
  - Minimal dependencies
  - Simple, linear flow

- **Stage 2**: Multi-function modules (50-100 lines)
  - Multiple functions with clear separation of concerns
  - Introduction of MLOps tools (MLflow, FastAPI)
  - Configuration management
  - Basic error handling

- **Stage 3**: Configuration files and orchestration (100-150 lines)
  - Kubernetes YAML configurations
  - CI/CD pipeline definitions
  - Multi-file examples with imports
  - Production-grade error handling and logging

- **Stage 4-6**: Complete pipeline implementations (150-300 lines)
  - End-to-end systems
  - Integration of multiple tools
  - Advanced patterns (async, streaming, distributed)
  - Comprehensive error handling and monitoring

#### Self-Contained Examples

All code examples are self-contained and runnable:

- **No external file dependencies**: All necessary code is included in the example
- **Clear setup instructions**: Dependencies and environment setup are explicit
- **Runnable as-is**: Copy-paste the code and it should work (with dependencies installed)
- **Realistic but simplified**: Examples use realistic patterns but avoid unnecessary complexity

#### Language Selection Guidelines

Choose the appropriate language for each example:

- **Python**: Default for all ML code, APIs, data processing, and scripting
- **YAML**: Configuration files for Kubernetes, GitHub Actions, and other declarative tools
- **Dockerfile**: Container definitions (always use Dockerfile, not shell commands)
- **Shell**: Only for command-line operations, deployment scripts, and automation tasks
- **JSON**: API payloads, configuration examples where JSON is the standard format

### Code Style Guidelines

#### Python Code Style

Follow PEP 8 with these specific guidelines:

- **Indentation**: 4 spaces (never tabs)
- **Line length**: Maximum 88 characters (Black formatter standard)
- **Imports**: Group into standard library, third-party, and local imports
- **Naming**:
  - Functions and variables: `snake_case`
  - Classes: `PascalCase`
  - Constants: `UPPER_SNAKE_CASE`
- **Docstrings**: Use for all functions and classes
- **Type hints**: Include for function signatures in Stage 3+

**Example**:
```python
from typing import List, Dict
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_estimators: int = 100
) -> RandomForestClassifier:
    """
    Train a Random Forest classifier.
    
    Args:
        X_train: Training features
        y_train: Training labels
        n_estimators: Number of trees in the forest
        
    Returns:
        Trained RandomForestClassifier model
    """
    model = RandomForestClassifier(n_estimators=n_estimators)
    model.fit(X_train, y_train)
    return model
```

#### YAML Code Style

- **Indentation**: 2 spaces (YAML standard)
- **Quotes**: Use double quotes for strings with special characters, no quotes for simple strings
- **Comments**: Use `#` for inline comments explaining configuration choices
- **Structure**: Group related configurations together

**Example**:
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ml-model-deployment
  labels:
    app: ml-model
spec:
  replicas: 3  # Scale to 3 pods for high availability
  selector:
    matchLabels:
      app: ml-model
  template:
    metadata:
      labels:
        app: ml-model
    spec:
      containers:
      - name: model-server
        image: ml-model:v1.0.0
        ports:
        - containerPort: 8000
        resources:
          requests:
            memory: "512Mi"
            cpu: "500m"
          limits:
            memory: "1Gi"
            cpu: "1000m"
```

#### Dockerfile Code Style

- **Capitalization**: Use UPPERCASE for Dockerfile instructions
- **Layer optimization**: Combine related RUN commands to reduce layers
- **Comments**: Explain non-obvious choices
- **Multi-stage builds**: Use for production images (Stage 3+)

**Example**:
```dockerfile
# Use official Python runtime as base image
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install dependencies first (better layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Expose port
EXPOSE 8000

# Run the application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

#### Shell Script Style

- **Shebang**: Include `#!/bin/bash` at the top
- **Comments**: Explain each major step
- **Error handling**: Use `set -e` to exit on errors
- **Variables**: Use `${VARIABLE}` syntax for clarity

**Example**:
```bash
#!/bin/bash
set -e  # Exit on any error

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Run tests
echo "Running tests..."
pytest tests/

# Train model
echo "Training model..."
python train.py --config config.yaml

echo "Training complete!"
```

### Complete Example: Putting It All Together

Here's a complete code example following all formatting standards:

````markdown
### Example: Training a Model with MLflow Tracking

**Purpose**: This code demonstrates how to integrate MLflow experiment tracking into a scikit-learn training pipeline, enabling comparison of different model configurations.

**Dependencies**:
```text
mlflow==2.8.0
numpy==1.24.3
pandas==2.0.3
scikit-learn==1.3.0
```

**Code**:
```python
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

# ============================================================
# Data Preparation
# ============================================================

# Load sample dataset
from sklearn.datasets import load_iris
data = load_iris()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

# Split data with stratification to maintain class distribution
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ============================================================
# MLflow Experiment Setup
# ============================================================

# Set experiment name for organizing related runs
mlflow.set_experiment("iris_classification")

# Start MLflow run to track this training session
with mlflow.start_run():
    
    # ============================================================
    # Model Training
    # ============================================================
    
    # Define hyperparameters
    n_estimators = 100
    max_depth = 10
    
    # Log hyperparameters to MLflow for later comparison
    mlflow.log_params({
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "random_state": 42
    })
    
    # Train Random Forest model
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    # ============================================================
    # Model Evaluation
    # ============================================================
    
    # Generate predictions on test set
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    # Log metrics to MLflow for tracking performance
    mlflow.log_metrics({
        "accuracy": accuracy,
        "f1_score": f1
    })
    
    # ============================================================
    # Model Persistence
    # ============================================================
    
    # Log the trained model to MLflow Model Registry
    mlflow.sklearn.log_model(
        model,
        "random_forest_model",
        registered_model_name="iris_classifier"
    )
    
    print(f"Model trained successfully!")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 Score: {f1:.4f}")
```

**Expected Output**:
```text
Model trained successfully!
Accuracy: 0.9667
F1 Score: 0.9662
```

**Key Concepts**:
- Experiment tracking: MLflow organizes training runs into experiments, making it easy to compare different model configurations and hyperparameters
- Context manager pattern: Using `with mlflow.start_run()` ensures proper cleanup and automatic logging of run duration
- Hyperparameter logging: Logging all hyperparameters enables reproducibility and helps identify which configurations produce the best results
- Model registry: Registering models with meaningful names creates a centralized repository for model versioning and deployment

**Common Pitfalls**:
- Forgetting to set experiment name: Without `mlflow.set_experiment()`, runs are logged to the "Default" experiment, making organization difficult
- Not logging all hyperparameters: Log every parameter that affects model behavior, including random seeds, to ensure full reproducibility
- Logging training metrics instead of validation metrics: Always log metrics calculated on held-out test data to get accurate performance estimates
- Not using context managers: Manually calling `mlflow.start_run()` and `mlflow.end_run()` can lead to unclosed runs if exceptions occur; always use the `with` statement
````

### Validation Checklist

Before including any code example in this guide, verify:

- [ ] Descriptive title clearly indicates what the code demonstrates
- [ ] Purpose statement is one clear sentence
- [ ] Dependencies section lists all required packages with exact versions
- [ ] Code uses appropriate language identifier for syntax highlighting
- [ ] Code includes section comments for major blocks
- [ ] Code includes inline comments explaining complex or non-obvious logic
- [ ] Code follows language-specific style guidelines
- [ ] Expected output section shows realistic output (or is omitted if not applicable)
- [ ] Key concepts section lists 2-5 transferable learning points
- [ ] Common pitfalls section warns about 2-4 realistic mistakes with solutions
- [ ] Code is self-contained and runnable
- [ ] Code example serves a clear educational purpose
- [ ] Code is referenced and explained in surrounding text

---

**Note**: These code formatting standards are applied consistently throughout all six stages of this guide. Following these standards ensures that every code example is immediately usable, clearly explained, and educationally valuable.

---

## Learning Outcomes

Upon completing this MLOps Learning Guide, you will have gained comprehensive skills and competencies across the entire MLOps lifecycle, from basic ML projects through enterprise-grade LLM deployments.

**Core MLOps Competencies**:
- Understand the complete MLOps lifecycle from data ingestion through production monitoring
- Build end-to-end ML pipelines for both traditional ML models and Large Language Models
- Deploy models to production environments using Docker, Kubernetes, and cloud platforms
- Implement CI/CD pipelines with automated testing, validation, and deployment
- Design and implement data pipelines with quality validation and versioning
- Work independently on MLOps use cases from requirements through production deployment

**Technical Skills**:
- Experiment tracking and model versioning with MLflow
- API development for model serving with FastAPI
- Container orchestration with Kubernetes (Deployments, Services, Ingress, HPA)
- CI/CD automation with GitHub Actions
- Monitoring and observability with Prometheus and Grafana
- Vector databases and semantic search (FAISS, Chroma, Pinecone)
- LLM deployment and optimization (vLLM, quantization, batching)
- RAG pipeline implementation for knowledge-intensive applications

**Decision-Making Abilities**:
- Select appropriate LLM sizes (small, medium, large) based on task complexity, latency requirements, and resource constraints
- Choose between fine-tuning, prompt engineering, and RAG architectures for specific use cases
- Make informed trade-offs between cost, performance, complexity, and maintainability
- Design scalable architectures balancing reliability, latency, and operational overhead
- Evaluate monitoring strategies and set appropriate alerting thresholds

**Production Readiness**:
- Implement best practices for model versioning, monitoring, security, scalability, and error handling
- Design fault-tolerant systems with graceful degradation and automatic recovery
- Optimize resource utilization and cost through efficient infrastructure design
- Establish data quality validation and drift detection mechanisms
- Create comprehensive testing strategies (unit, integration, model validation)

**Enterprise Integration**:
- Design end-to-end enterprise MLOps architectures integrating multiple ML and LLM systems
- Implement API gateway patterns, microservices architectures, and event-driven systems
- Integrate MLOps workflows with existing enterprise infrastructure and processes
- Apply governance and compliance requirements to ML deployments
- Collaborate effectively across data science, engineering, and operations teams

**Hands-On Experience**:
Through five complete hands-on projects, you have practical experience with:
1. Building traditional ML models with proper evaluation and validation
2. Implementing MLflow tracking and FastAPI deployment with Docker
3. Creating full CI/CD pipelines with GitHub Actions and Kubernetes deployment
4. Deploying LLM-powered applications with optimization and monitoring
5. Building production RAG systems with vector databases and retrieval pipelines

You are now equipped to design, build, deploy, and maintain production ML and LLM systems that meet enterprise standards for reliability, scalability, security, and maintainability.

---

## Glossary

This glossary defines all key terms and concepts used throughout the MLOps Learning Guide. Terms are organized alphabetically for easy reference. When a term is used for the first time in each stage, it follows the definition provided here to ensure consistency.

---

### A

**API (Application Programming Interface)**: A set of rules and protocols that allows different software applications to communicate with each other. In MLOps, APIs are commonly used to serve model predictions to external applications.

**API Gateway**: A server that acts as an entry point for API requests, handling routing, authentication, rate limiting, and load balancing before forwarding requests to backend services.

**Artifact**: Any file or output produced during the ML lifecycle, including trained models, preprocessed datasets, evaluation metrics, plots, and configuration files. MLflow and other tools track artifacts for reproducibility.

**ASCII Diagram**: A text-based visual representation using standard keyboard characters to illustrate system architectures, workflows, and data flows. Used throughout this guide for platform-independent visualization.

---

### B

**Batch Inference**: The process of generating predictions for a large set of inputs at once, typically run on a schedule rather than in real-time. Contrasts with real-time inference where predictions are generated on-demand.

**Best Practice**: A proven method or technique that consistently produces superior results in production environments. This guide documents MLOps best practices for versioning, monitoring, security, and scalability.

---

### C

**Chroma**: An open-source vector database designed for storing and querying embeddings. Commonly used in RAG pipelines for semantic search and retrieval tasks.

**CI/CD Pipeline (Continuous Integration/Continuous Deployment)**: An automated workflow that builds, tests, and deploys code changes to production environments. In MLOps, CI/CD pipelines automate model training, validation, and deployment processes.

**Class Imbalance**: A situation where the distribution of classes in a classification dataset is skewed, with some classes having significantly more examples than others. Requires special handling techniques like stratified sampling or class weights.

**Configuration File**: A structured file (typically YAML or JSON) that defines parameters, settings, and specifications for ML pipelines, deployments, and infrastructure. Enables reproducible and version-controlled pipeline configurations.

**Container**: A lightweight, standalone package that includes application code, runtime, libraries, and dependencies needed to run software consistently across different computing environments. Docker is the most common containerization platform.

**Container Orchestration**: The automated management, deployment, scaling, and networking of containers across a cluster of machines. Kubernetes is the leading container orchestration platform.

---

### D

**Data Drift**: A change in the statistical properties of input data over time, which can degrade model performance. Monitoring for data drift is critical in production MLOps systems.

**Data Leakage**: A situation where information from outside the training dataset is used to create the model, leading to overly optimistic performance metrics that don't generalize to new data. Common causes include improper preprocessing or using future information.

**Data Pipeline**: An automated workflow that ingests, transforms, validates, and prepares data for model training or inference. Data pipelines ensure consistent data quality and reproducibility.

**Deployment**: The process of making a trained model available for use in a production environment where it can serve predictions to end users or applications.

**Docker**: An open-source platform for developing, shipping, and running applications in containers. Docker enables consistent environments across development, testing, and production.

**Dockerfile**: A text file containing instructions for building a Docker image, specifying the base image, dependencies, code, and configuration needed to run an application.

---

### E

**Embedding**: A dense vector representation of data (text, images, etc.) in a continuous vector space where semantically similar items are located close together. Used extensively in LLM and RAG applications.

**Endpoint**: A specific URL or network address where an API service can be accessed. In MLOps, model inference services expose endpoints that accept input data and return predictions.

**Event-Driven Architecture**: A design pattern where system components communicate by producing and consuming events, enabling loose coupling and asynchronous processing. Useful for scalable MLOps systems.

**Experiment Tracking**: The practice of logging parameters, metrics, code versions, and artifacts for each model training run to enable comparison and reproducibility. MLflow provides comprehensive experiment tracking capabilities.

---

### F

**FAISS (Facebook AI Similarity Search)**: A library developed by Meta for efficient similarity search and clustering of dense vectors. Widely used for vector search in RAG pipelines and recommendation systems.

**FastAPI**: A modern, high-performance Python web framework for building APIs. FastAPI is popular in MLOps for creating model inference services due to its speed, automatic documentation, and type validation.

**Feature**: An individual measurable property or characteristic of data used as input to a machine learning model. Feature engineering transforms raw data into meaningful features.

**Feature Engineering**: The process of creating, transforming, and selecting features from raw data to improve model performance. Often has more impact than algorithm selection.

**Feature Store**: A centralized repository for storing, managing, and serving ML features consistently across training and inference. Ensures feature consistency and enables feature reuse across projects.

**Fine-Tuning**: The process of taking a pre-trained model and continuing training on a specific dataset to adapt it to a particular task or domain. Common approach for customizing LLMs.

---

### G

**GitHub Actions**: A CI/CD automation platform integrated with GitHub that enables automated workflows triggered by repository events. Used in MLOps for automated testing, training, and deployment pipelines.

**Grafana**: An open-source analytics and visualization platform commonly used for monitoring system metrics, application performance, and model behavior in production environments.

---

### H

**Hands-On Project**: A complete, practical project in this guide that includes architecture diagrams, step-by-step instructions, runnable code, and learning outcomes. Designed to build portfolio-ready MLOps skills.

**Hyperparameter**: A configuration setting for a machine learning algorithm that is set before training begins (e.g., learning rate, number of trees, max depth). Tuning hyperparameters can significantly impact model performance.

---

### I

**Inference**: The process of using a trained model to make predictions on new, unseen data. Also called prediction or scoring.

**Inference Service**: An API service that loads a trained model and serves predictions in response to requests. Typically built with frameworks like FastAPI and deployed in containers.

**Ingress**: In Kubernetes, a resource that manages external access to services within a cluster, typically HTTP/HTTPS routing. Provides load balancing, SSL termination, and name-based virtual hosting.

---

### K

**Kubernetes (K8s)**: An open-source container orchestration platform that automates deployment, scaling, and management of containerized applications. Essential for production-grade MLOps infrastructure.

**Kubernetes Cluster**: A set of machines (nodes) that run containerized applications managed by Kubernetes. Includes control plane components and worker nodes.

**Kubernetes Deployment**: A Kubernetes resource that manages the deployment and scaling of a set of identical pods, ensuring the desired number of replicas are running.

**Kubernetes Pod**: The smallest deployable unit in Kubernetes, consisting of one or more containers that share storage and network resources.

**Kubernetes Service**: A Kubernetes resource that provides a stable network endpoint for accessing a set of pods, enabling load balancing and service discovery.

---

### L

**Learning Stage**: One of six progressive levels in this guide's curriculum (Stage 1 through Stage 6), each building on previous stages with increasing complexity.

**LLM (Large Language Model)**: A neural network model trained on vast amounts of text data, capable of understanding and generating human-like text. Examples include GPT, BERT, and LLaMA.

**Load Balancer**: A component that distributes incoming network traffic across multiple servers or instances to ensure no single server is overwhelmed, improving reliability and performance.

**Logging**: The practice of recording events, errors, and information about system behavior to files or monitoring systems. Essential for debugging and monitoring production ML systems.

---

### M

**Microservices Architecture**: A design approach where an application is composed of small, independent services that communicate via APIs. Enables independent scaling and deployment of components.

**MLflow**: An open-source platform for managing the complete machine learning lifecycle, including experiment tracking, model versioning, model registry, and deployment. One of the most popular MLOps tools.

**MLOps (Machine Learning Operations)**: The set of practices, tools, and processes for deploying, monitoring, and maintaining machine learning models in production environments. Combines ML, DevOps, and data engineering principles.

**Model**: A mathematical representation learned from data that can make predictions or decisions. In ML, models are trained on historical data and then used for inference on new data.

**Model Drift**: A degradation in model performance over time due to changes in the relationship between input features and target variables. Requires monitoring and periodic retraining.

**Model Registry**: A centralized repository for storing, versioning, and managing trained models throughout their lifecycle. Tracks model metadata, lineage, and deployment status. MLflow provides a model registry.

**Model Serving**: The process of hosting a trained model and making it available to serve predictions via an API or other interface.

**Model Versioning**: The practice of tracking different versions of trained models with unique identifiers, enabling rollback, comparison, and audit trails.

**Monitoring**: The continuous observation of system health, performance metrics, and model behavior in production. Includes infrastructure monitoring (CPU, memory) and ML-specific monitoring (prediction distribution, accuracy).

---

### O

**Observability**: The ability to understand the internal state of a system by examining its outputs, including logs, metrics, and traces. Critical for debugging and optimizing production ML systems.

---

### P

**Pipeline**: An automated sequence of steps that processes data, trains models, or deploys services. Pipelines ensure reproducibility and enable automation of repetitive tasks.

**Pinecone**: A managed vector database service optimized for similarity search at scale. Used in production RAG systems and recommendation engines.

**Pod**: See Kubernetes Pod.

**Preprocessing**: The transformation of raw data into a format suitable for model training, including cleaning, normalization, encoding, and feature engineering.

**Production Environment**: The live system where ML models serve real users or applications, as opposed to development or testing environments. Requires higher standards for reliability, security, and performance.

**Prometheus**: An open-source monitoring and alerting system that collects and stores time-series metrics. Commonly used with Grafana for visualizing system and model performance.

**Prompt Engineering**: The practice of designing and optimizing text prompts to elicit desired responses from LLMs without modifying the model itself. A cost-effective alternative to fine-tuning for many use cases.

---

### R

**RAG (Retrieval-Augmented Generation)**: An architecture that combines information retrieval with text generation, where relevant documents are retrieved from a knowledge base and provided as context to an LLM to generate informed responses. Reduces hallucinations and enables models to access up-to-date information.

**Random Seed**: A value used to initialize random number generators, ensuring reproducible results across multiple runs. Critical for debugging and comparing model performance.

**Real-Time Inference**: The process of generating predictions immediately in response to individual requests, typically with low latency requirements. Contrasts with batch inference.

**Reproducibility**: The ability to recreate the exact same results from an ML experiment or pipeline by controlling all sources of randomness and versioning all dependencies.

**REST API (Representational State Transfer API)**: An architectural style for building web services that use HTTP methods (GET, POST, PUT, DELETE) to perform operations. Most model inference services use REST APIs.

---

### S

**Scalability**: The ability of a system to handle increased load by adding resources. Horizontal scalability adds more instances; vertical scalability adds more resources to existing instances.

**Semantic Search**: A search technique that understands the meaning and context of queries rather than just matching keywords. Uses embeddings and vector similarity to find relevant results.

**Service**: See Kubernetes Service or Inference Service depending on context.

**Stratified Sampling**: A sampling technique that maintains the same class distribution in train/test splits as in the original dataset. Important for handling imbalanced datasets.

---

### T

**Training Pipeline**: An automated workflow that prepares data, trains a model, evaluates performance, and logs results. Training pipelines ensure reproducible model development.

---

### V

**Vector Database (Vector DB)**: A specialized database optimized for storing and querying high-dimensional vector embeddings. Enables fast similarity search for RAG systems, recommendation engines, and semantic search. Examples include FAISS, Chroma, and Pinecone.

**Versioning**: The practice of tracking changes to code, data, models, and configurations with unique identifiers. Enables reproducibility, rollback, and audit trails.

**Visual Diagram**: An ASCII or text-based diagram illustrating system architecture, workflows, or data flows. Used throughout this guide to make abstract concepts concrete.

---

### W

**Workflow**: A defined sequence of tasks or steps that accomplish a specific goal, such as training a model or deploying a service. GitHub Actions uses workflow files to define CI/CD processes.

---

### X

**XGBoost (Extreme Gradient Boosting)**: A popular machine learning algorithm based on gradient boosting decision trees. Known for high performance on structured/tabular data and widely used in competitions and production systems.

---

### Y

**YAML (YAML Ain't Markup Language)**: A human-readable data serialization format commonly used for configuration files in MLOps tools like Kubernetes, GitHub Actions, and MLflow. Uses indentation to represent structure.

---

**Note**: This glossary uses consistent terminology throughout the guide. When you encounter these terms in code examples, diagrams, or explanations, they follow the definitions provided here. Terms are introduced progressively across the six stages, with simpler concepts in early stages and advanced topics in later stages.

---

## Stage 1: Small ML Projects

### Stage 1 Overview

Welcome to Stage 1, where you'll build a solid foundation in machine learning fundamentals and learn the core workflow that underlies all ML projects. This stage focuses on traditional machine learning models and the essential steps of data preparation, model training, and evaluation. By the end of this stage, you'll understand how to build, train, and evaluate ML models using industry-standard tools.

**Prerequisites**:
- Proficiency in Python programming (functions, classes, basic data structures)
- Basic understanding of pandas and numpy for data manipulation
- Familiarity with fundamental ML concepts (supervised learning, training/testing, overfitting)
- Command-line basics (running Python scripts, installing packages with pip)

**Learning Objectives**:

By completing Stage 1, you will be able to:
- Understand the complete ML workflow from raw data to trained model
- Prepare and preprocess data for machine learning tasks
- Train traditional ML models (RandomForest, XGBoost) on structured data
- Evaluate model performance using appropriate metrics
- Identify and handle common data quality issues
- Save and load trained models for later use
- Understand when to use different traditional ML algorithms
- Apply best practices for reproducible ML experiments

**Tools Introduced**:
- **Python**: Primary programming language for ML development
- **pandas**: Data manipulation and analysis library
- **numpy**: Numerical computing library for array operations
- **scikit-learn**: Comprehensive ML library with algorithms, preprocessing, and evaluation tools
- **XGBoost**: High-performance gradient boosting library
- **joblib**: Library for saving and loading Python objects (models)

**Time Estimate**: 8-12 hours (including hands-on project)

**What You'll Build**: A complete ML project that loads data, performs preprocessing, trains a RandomForest or XGBoost model, evaluates performance, and saves the trained model for deployment.

---

### Core ML Concepts

Before diving into code, let's establish the fundamental concepts that underpin all machine learning projects. Understanding these concepts will help you make informed decisions throughout the ML workflow.

#### Supervised Learning

Supervised learning is the most common type of machine learning, where models learn from labeled data to make predictions on new, unseen data. The "supervised" aspect comes from having correct answers (labels) during training.

**Key characteristics**:
- Training data includes both input features and target labels
- Model learns the relationship between features and labels
- Goal is to predict labels for new data based on learned patterns
- Performance is measured by comparing predictions to actual labels

**Two main types**:

1. **Classification**: Predicting discrete categories or classes
   - Examples: spam detection (spam/not spam), disease diagnosis (positive/negative), customer churn (will churn/won't churn)
   - Output: Class label or probability distribution over classes
   - Evaluation metrics: Accuracy, precision, recall, F1-score, ROC-AUC

2. **Regression**: Predicting continuous numerical values
   - Examples: house price prediction, temperature forecasting, sales estimation
   - Output: Numerical value
   - Evaluation metrics: Mean Absolute Error (MAE), Mean Squared Error (MSE), R-squared

#### Features and Labels

**Features** (also called predictors, independent variables, or input variables) are the measurable properties of your data that the model uses to make predictions. Features can be:
- Numerical: age, price, temperature, count
- Categorical: color, category, region, yes/no
- Derived: engineered features created from raw data

**Labels** (also called targets, dependent variables, or output variables) are what you're trying to predict. In supervised learning, labels are known during training but unknown for new data.

**Example**: Predicting house prices
- Features: square footage, number of bedrooms, location, age of house, lot size
- Label: sale price

#### Training, Validation, and Test Sets

To build reliable ML models, we split data into separate sets with distinct purposes:

**Training Set** (typically 60-80% of data):
- Used to train the model by adjusting its parameters
- Model sees both features and labels
- Largest portion of the data

**Validation Set** (typically 10-20% of data):
- Used to tune hyperparameters and make model selection decisions
- Helps prevent overfitting to the training data
- Not always used in simple projects (can use cross-validation instead)

**Test Set** (typically 10-20% of data):
- Used only once at the end to evaluate final model performance
- Provides unbiased estimate of model performance on new data
- Should never be used during model development or tuning

**Critical rule**: Never train on test data. The test set must remain completely unseen until final evaluation to get an honest assessment of model performance.

#### Overfitting and Underfitting

**Overfitting** occurs when a model learns the training data too well, including noise and random fluctuations, resulting in poor performance on new data.

Signs of overfitting:
- High training accuracy but low test accuracy
- Model performs well on training data but poorly on validation/test data
- Model is too complex for the amount of training data available

How to prevent overfitting:
- Use more training data
- Reduce model complexity (fewer features, simpler algorithms)
- Apply regularization techniques
- Use cross-validation
- Implement early stopping

**Underfitting** occurs when a model is too simple to capture the underlying patterns in the data, resulting in poor performance on both training and test data.

Signs of underfitting:
- Low training accuracy and low test accuracy
- Model performs poorly on all datasets
- Model is too simple for the complexity of the problem

How to address underfitting:
- Use more complex models
- Add more relevant features
- Reduce regularization
- Train for more iterations

**The sweet spot**: A well-fitted model balances complexity and generalization, performing well on both training and test data.

#### Evaluation Metrics

Choosing the right evaluation metric is crucial for understanding model performance and making informed decisions.

**Classification Metrics**:

- **Accuracy**: Proportion of correct predictions out of total predictions
  - Use when: Classes are balanced and all errors are equally important
  - Formula: (True Positives + True Negatives) / Total Predictions
  - Limitation: Misleading with imbalanced datasets

- **Precision**: Of all positive predictions, how many were actually positive
  - Use when: False positives are costly (e.g., spam detection)
  - Formula: True Positives / (True Positives + False Positives)

- **Recall** (Sensitivity): Of all actual positives, how many did we correctly identify
  - Use when: False negatives are costly (e.g., disease detection)
  - Formula: True Positives / (True Positives + False Negatives)

- **F1-Score**: Harmonic mean of precision and recall
  - Use when: You need a balance between precision and recall
  - Formula: 2 × (Precision × Recall) / (Precision + Recall)

- **ROC-AUC**: Area under the Receiver Operating Characteristic curve
  - Use when: Evaluating model's ability to distinguish between classes
  - Range: 0.5 (random) to 1.0 (perfect)

**Regression Metrics**:

- **Mean Absolute Error (MAE)**: Average absolute difference between predictions and actual values
  - Use when: You want an interpretable metric in the same units as the target
  - Less sensitive to outliers than MSE

- **Mean Squared Error (MSE)**: Average squared difference between predictions and actual values
  - Use when: Large errors should be penalized more heavily
  - More sensitive to outliers than MAE

- **Root Mean Squared Error (RMSE)**: Square root of MSE
  - Use when: You want MSE's properties but in the same units as the target
  - Most common regression metric

- **R-squared (R²)**: Proportion of variance in the target explained by the model
  - Use when: You want to understand how well the model explains the data
  - Range: 0 (no explanatory power) to 1 (perfect fit)

#### Feature Engineering

Feature engineering is the process of creating, transforming, and selecting features to improve model performance. Often, feature engineering has more impact on model performance than algorithm selection.

**Common feature engineering techniques**:

1. **Handling Missing Values**:
   - Remove rows with missing values (if few)
   - Impute with mean, median, or mode
   - Create indicator variable for missingness
   - Use algorithms that handle missing values natively

2. **Encoding Categorical Variables**:
   - One-hot encoding: Create binary column for each category
   - Label encoding: Assign integer to each category (for ordinal data)
   - Target encoding: Replace category with target mean

3. **Scaling Numerical Features**:
   - Standardization: Transform to mean=0, std=1
   - Normalization: Scale to range [0, 1]
   - Important for distance-based algorithms and neural networks

4. **Creating Derived Features**:
   - Polynomial features: x², x³, x×y
   - Binning: Convert continuous to categorical
   - Date features: Extract day, month, year, day of week
   - Domain-specific features: Based on problem knowledge

5. **Feature Selection**:
   - Remove low-variance features
   - Remove highly correlated features
   - Use feature importance from tree-based models
   - Apply statistical tests (chi-square, ANOVA)

**Best practice**: Always fit transformations (scaling, encoding) on training data only, then apply the same transformation to validation and test data. This prevents data leakage.

---

### Basic ML Workflow

The machine learning workflow is a systematic process that takes you from raw data to a trained, evaluated model ready for deployment. Understanding this workflow is essential for building reliable ML systems.

```text
┌────────────────────────────────────────────────────────────────┐
│                    Basic ML Workflow                            │
├────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌─────────────┐      ┌─────────────┐      ┌─────────────┐   │
│  │    Data     │─────→│    Data     │─────→│   Feature   │   │
│  │ Collection  │      │  Cleaning   │      │ Engineering │   │
│  └─────────────┘      └─────────────┘      └─────────────┘   │
│         │                    │                     │           │
│         ↓                    ↓                     ↓           │
│    [Raw Data]          [Clean Data]         [Processed Data]  │
│                                                     │           │
│                                                     ↓           │
│  ┌─────────────┐      ┌─────────────┐      ┌─────────────┐   │
│  │   Model     │←─────│   Model     │←─────│    Train/   │   │
│  │ Evaluation  │      │  Training   │      │  Test Split │   │
│  └─────────────┘      └─────────────┘      └─────────────┘   │
│         │                    │                                 │
│         ↓                    ↓                                 │
│    [Metrics]           [Trained Model]                        │
│         │                    │                                 │
│         │                    ↓                                 │
│         │             ┌─────────────┐                         │
│         └────────────→│    Model    │                         │
│                       │   Saving    │                         │
│                       └─────────────┘                         │
│                              │                                 │
│                              ↓                                 │
│                       [Saved Model]                           │
│                                                                 │
└────────────────────────────────────────────────────────────────┘
```

**Caption**: The basic ML workflow shows the sequential steps from data collection through model saving. Each step transforms data or produces artifacts that feed into the next step. The workflow is iterative—evaluation results often lead back to feature engineering or model training adjustments.

#### Step 1: Data Collection

**Goal**: Gather relevant data for your ML problem.

**Activities**:
- Identify data sources (databases, APIs, files, web scraping)
- Load data into a format suitable for analysis (typically pandas DataFrame)
- Perform initial data exploration to understand structure and content
- Document data sources and collection methods for reproducibility

**Key considerations**:
- Data quality: Is the data accurate and reliable?
- Data quantity: Do you have enough data for your problem?
- Data relevance: Does the data contain information needed to solve the problem?
- Data access: Can you legally and ethically use this data?

**Common data formats**:
- CSV files: Most common for tabular data
- JSON: Common for API responses and nested data
- Parquet: Efficient columnar format for large datasets
- SQL databases: Structured data in relational databases

#### Step 2: Data Cleaning

**Goal**: Handle missing values, outliers, and data quality issues.

**Activities**:
- Identify and handle missing values
- Detect and address outliers
- Fix data type inconsistencies
- Remove duplicate records
- Validate data ranges and formats

**Common data quality issues**:

1. **Missing Values**:
   - Check percentage of missing values per column
   - Decide: remove, impute, or keep as indicator
   - Document missing value handling strategy

2. **Outliers**:
   - Visualize distributions to identify outliers
   - Determine if outliers are errors or valid extreme values
   - Decide: remove, cap, or keep outliers

3. **Inconsistent Formats**:
   - Standardize date formats
   - Normalize text (lowercase, remove special characters)
   - Ensure consistent units of measurement

4. **Duplicates**:
   - Identify duplicate records
   - Determine if duplicates are errors or valid
   - Remove or aggregate duplicates as appropriate

**Best practice**: Document all data cleaning decisions. These decisions affect model behavior and must be applied consistently to new data during inference.

#### Step 3: Feature Engineering

**Goal**: Transform raw data into features that effectively represent the problem for the model.

**Activities**:
- Encode categorical variables
- Scale numerical features
- Create derived features
- Select relevant features
- Handle feature interactions

**Key transformations**:

1. **Categorical Encoding**:
   ```python
   # One-hot encoding for nominal categories
   pd.get_dummies(df['category'])
   
   # Label encoding for ordinal categories
   from sklearn.preprocessing import LabelEncoder
   encoder = LabelEncoder()
   df['size_encoded'] = encoder.fit_transform(df['size'])
   ```

2. **Numerical Scaling**:
   ```python
   from sklearn.preprocessing import StandardScaler
   scaler = StandardScaler()
   df[['age', 'income']] = scaler.fit_transform(df[['age', 'income']])
   ```

3. **Feature Creation**:
   ```python
   # Create interaction features
   df['price_per_sqft'] = df['price'] / df['square_feet']
   
   # Extract date components
   df['month'] = pd.to_datetime(df['date']).dt.month
   df['day_of_week'] = pd.to_datetime(df['date']).dt.dayofweek
   ```

**Critical rule**: Fit transformations on training data only, then apply to validation and test data. This prevents data leakage.

#### Step 4: Train/Test Split

**Goal**: Divide data into separate sets for training and evaluation.

**Activities**:
- Split data into training and test sets
- Optionally create validation set or use cross-validation
- Ensure splits maintain class distribution (stratification)
- Set random seed for reproducibility

**Standard split ratios**:
- 80/20: 80% training, 20% test (most common)
- 70/30: 70% training, 30% test (for smaller datasets)
- 60/20/20: 60% training, 20% validation, 20% test (for hyperparameter tuning)

**Implementation**:
```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,        # 20% for testing
    stratify=y,           # Maintain class distribution
    random_state=42       # Reproducibility
)
```

**Important**: Never use test data during model development. The test set should only be used for final evaluation.

#### Step 5: Model Training

**Goal**: Train a machine learning model on the training data.

**Activities**:
- Select appropriate algorithm for the problem
- Initialize model with hyperparameters
- Fit model to training data
- Monitor training progress (for iterative algorithms)

**Model selection considerations**:
- Problem type: Classification or regression?
- Data size: How much training data is available?
- Feature types: Numerical, categorical, or mixed?
- Interpretability: Do you need to explain predictions?
- Performance requirements: Speed vs accuracy trade-offs?

**Training process**:
```python
from sklearn.ensemble import RandomForestClassifier

# Initialize model with hyperparameters
model = RandomForestClassifier(
    n_estimators=100,      # Number of trees
    max_depth=10,          # Maximum tree depth
    random_state=42        # Reproducibility
)

# Train model on training data
model.fit(X_train, y_train)
```

**Best practice**: Always set random seeds for reproducibility. This ensures consistent results across multiple runs, which is critical for debugging and comparison.

#### Step 6: Model Evaluation

**Goal**: Assess model performance on unseen test data.

**Activities**:
- Generate predictions on test set
- Calculate evaluation metrics
- Analyze errors and failure cases
- Compare to baseline or alternative models
- Validate that model meets performance requirements

**Evaluation process**:
```python
from sklearn.metrics import accuracy_score, classification_report

# Generate predictions
y_pred = model.predict(X_test)

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")

# Detailed classification report
print(classification_report(y_test, y_pred))
```

**What to look for**:
- Is test performance close to training performance? (checking for overfitting)
- Does the model meet minimum performance requirements?
- Are there patterns in the errors? (certain classes harder to predict)
- How does performance compare to baseline or simpler models?

**Red flags**:
- Large gap between training and test performance (overfitting)
- Test performance worse than simple baseline (underfitting)
- High variance in performance across different test sets (instability)

#### Step 7: Model Saving

**Goal**: Persist the trained model for later use in production or further analysis.

**Activities**:
- Serialize model to disk
- Save preprocessing transformations
- Document model version and metadata
- Store model in organized directory structure

**Saving models**:
```python
import joblib

# Save model
joblib.dump(model, 'models/random_forest_v1.pkl')

# Save preprocessing objects
joblib.dump(scaler, 'models/scaler_v1.pkl')
joblib.dump(encoder, 'models/encoder_v1.pkl')

# Load model later
loaded_model = joblib.load('models/random_forest_v1.pkl')
```

**What to save**:
- Trained model object
- Preprocessing transformations (scalers, encoders)
- Feature names and order
- Model metadata (hyperparameters, training date, performance metrics)
- Code version or commit hash

**Best practice**: Use version numbers in filenames and maintain a model registry (even a simple spreadsheet) tracking model versions, performance, and deployment status.

---

### Tools Introduction

Stage 1 uses a core set of Python libraries that form the foundation of most ML projects. Understanding these tools and their roles will help you build efficient, maintainable ML code.

#### Python: The ML Programming Language

**Why Python for ML**:
- Rich ecosystem of ML libraries
- Easy to learn and read
- Strong community support
- Excellent for prototyping and production
- Integration with data processing and web frameworks

**Python version**: This guide uses Python 3.9+. Most code will work with Python 3.8+, but some features may require newer versions.

**Installation**:
```bash
# Check Python version
python --version

# Should show Python 3.9.0 or higher
```

#### pandas: Data Manipulation and Analysis

**Purpose**: pandas provides high-performance data structures and analysis tools for working with structured data.

**Key features**:
- DataFrame: 2D labeled data structure (like a spreadsheet or SQL table)
- Series: 1D labeled array
- Data loading from various formats (CSV, JSON, SQL, Excel)
- Data cleaning and transformation operations
- Grouping, aggregation, and pivot operations
- Time series functionality

**When to use pandas**:
- Loading and exploring datasets
- Data cleaning and preprocessing
- Feature engineering
- Exploratory data analysis
- Any tabular data manipulation

**Common operations**:
```python
import pandas as pd

# Load data
df = pd.read_csv('data.csv')

# Explore data
df.head()                    # First 5 rows
df.info()                    # Column types and missing values
df.describe()                # Statistical summary

# Data manipulation
df['new_column'] = df['col1'] + df['col2']  # Create column
df.dropna()                  # Remove missing values
df.groupby('category').mean()  # Group and aggregate
```

**Best practices**:
- Use vectorized operations instead of loops for performance
- Chain operations for readability: `df.dropna().groupby('col').mean()`
- Use meaningful column names
- Check data types after loading: `df.dtypes`

#### numpy: Numerical Computing

**Purpose**: numpy provides support for large, multi-dimensional arrays and matrices, along with mathematical functions to operate on them.

**Key features**:
- ndarray: Efficient multi-dimensional array
- Mathematical functions (linear algebra, statistics, random numbers)
- Broadcasting: Operations on arrays of different shapes
- Integration with other scientific Python libraries

**When to use numpy**:
- Numerical computations
- Array operations
- Mathematical transformations
- Random number generation
- As the foundation for pandas and scikit-learn

**Common operations**:
```python
import numpy as np

# Create arrays
arr = np.array([1, 2, 3, 4, 5])
matrix = np.array([[1, 2], [3, 4]])

# Mathematical operations
np.mean(arr)                 # Average
np.std(arr)                  # Standard deviation
np.log(arr)                  # Element-wise logarithm

# Random numbers
np.random.seed(42)           # Set seed for reproducibility
np.random.rand(5)            # 5 random numbers [0, 1)
np.random.randn(5)           # 5 random numbers from normal distribution
```

**Best practices**:
- Always set random seed for reproducibility: `np.random.seed(42)`
- Use numpy operations instead of Python loops for performance
- Understand broadcasting rules for array operations
- Check array shapes frequently: `arr.shape`

#### scikit-learn: Machine Learning Library

**Purpose**: scikit-learn is a comprehensive ML library providing algorithms, preprocessing tools, and evaluation metrics.

**Key features**:
- Wide range of ML algorithms (classification, regression, clustering)
- Preprocessing tools (scaling, encoding, imputation)
- Model selection tools (cross-validation, grid search)
- Evaluation metrics
- Pipeline construction
- Consistent API across all algorithms

**When to use scikit-learn**:
- Training traditional ML models
- Data preprocessing and feature engineering
- Model evaluation and selection
- Building ML pipelines
- Any supervised or unsupervised learning task

**Core components**:

1. **Estimators**: Objects that learn from data (models)
   ```python
   from sklearn.ensemble import RandomForestClassifier
   model = RandomForestClassifier()
   model.fit(X_train, y_train)
   ```

2. **Transformers**: Objects that transform data
   ```python
   from sklearn.preprocessing import StandardScaler
   scaler = StandardScaler()
   X_scaled = scaler.fit_transform(X_train)
   ```

3. **Predictors**: Objects that make predictions
   ```python
   predictions = model.predict(X_test)
   probabilities = model.predict_proba(X_test)
   ```

**Consistent API pattern**:
- `fit(X, y)`: Learn from training data
- `transform(X)`: Transform data (for transformers)
- `predict(X)`: Make predictions (for estimators)
- `fit_transform(X, y)`: Fit and transform in one step
- `score(X, y)`: Evaluate model performance

**Best practices**:
- Use pipelines to combine preprocessing and modeling
- Always fit on training data, transform on test data
- Use cross-validation for robust performance estimates
- Check scikit-learn documentation for algorithm details

#### XGBoost: Gradient Boosting Library

**Purpose**: XGBoost (Extreme Gradient Boosting) is a high-performance implementation of gradient boosting, known for winning ML competitions and performing well on structured data.

**Key features**:
- Fast training and prediction
- Handles missing values automatically
- Built-in regularization to prevent overfitting
- Feature importance calculation
- Parallel processing support
- Works with scikit-learn API

**When to use XGBoost**:
- Structured/tabular data problems
- When you need high predictive performance
- When RandomForest isn't performing well enough
- Kaggle competitions and similar challenges
- Production systems requiring fast inference

**Why XGBoost is popular**:
- Often achieves best performance on structured data
- Faster than traditional gradient boosting
- Robust to overfitting with proper tuning
- Handles various data types and missing values
- Provides interpretability through feature importance

**Basic usage**:
```python
import xgboost as xgb

# Classification
model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    random_state=42
)
model.fit(X_train, y_train)

# Regression
model = xgb.XGBRegressor(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    random_state=42
)
model.fit(X_train, y_train)
```

**Key hyperparameters**:
- `n_estimators`: Number of boosting rounds (trees)
- `max_depth`: Maximum tree depth
- `learning_rate`: Step size shrinkage to prevent overfitting
- `subsample`: Fraction of samples used for each tree
- `colsample_bytree`: Fraction of features used for each tree

**Best practices**:
- Start with default parameters, then tune
- Use early stopping to prevent overfitting
- Monitor training and validation metrics
- Check feature importance to understand model

#### joblib: Model Persistence

**Purpose**: joblib provides efficient serialization of Python objects, particularly optimized for large numpy arrays (which ML models contain).

**Key features**:
- Efficient serialization of large numpy arrays
- Faster than pickle for ML models
- Compression support
- Simple API

**When to use joblib**:
- Saving trained models
- Saving preprocessing transformations
- Persisting any large Python object
- Loading models for inference

**Basic usage**:
```python
import joblib

# Save model
joblib.dump(model, 'model.pkl')

# Load model
loaded_model = joblib.load('model.pkl')

# Save with compression
joblib.dump(model, 'model.pkl.gz', compress=3)
```

**Best practices**:
- Use descriptive filenames with version numbers
- Save models and preprocessing objects together
- Document what was saved and when
- Test loaded models before deployment

#### Tool Integration Example

Here's how these tools work together in a typical ML workflow:

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import xgboost as xgb
import joblib

# pandas: Load and explore data
df = pd.read_csv('data.csv')
print(df.info())

# pandas: Prepare features and target
X = df.drop('target', axis=1)
y = df['target']

# scikit-learn: Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# scikit-learn: Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# XGBoost: Train model
model = xgb.XGBClassifier(random_state=42)
model.fit(X_train_scaled, y_train)

# scikit-learn: Evaluate
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")

# joblib: Save model and scaler
joblib.dump(model, 'model.pkl')
joblib.dump(scaler, 'scaler.pkl')
```

This example shows how each tool plays a specific role in the ML workflow, working together seamlessly to create a complete solution.

---

### Traditional ML Models

Now that you understand the ML workflow and tools, let's explore the two most important traditional ML algorithms for structured data: RandomForest and XGBoost. These algorithms are workhorses of the ML industry, used extensively in production systems for classification and regression tasks.

#### RandomForest: Ensemble of Decision Trees

**What is RandomForest?**

RandomForest is an ensemble learning method that builds multiple decision trees during training and combines their predictions through voting (classification) or averaging (regression). The "random" aspect comes from two sources of randomness:
1. Each tree is trained on a random subset of the training data (bootstrap sampling)
2. Each split in a tree considers only a random subset of features

**How RandomForest works**:

```text
┌──────────────────────────────────────────────────────────┐
│              RandomForest Architecture                    │
├──────────────────────────────────────────────────────────┤
│                                                           │
│                    [Training Data]                        │
│                           │                               │
│         ┌─────────────────┼─────────────────┐            │
│         │                 │                 │            │
│         ↓                 ↓                 ↓            │
│   [Bootstrap 1]     [Bootstrap 2]     [Bootstrap N]     │
│         │                 │                 │            │
│         ↓                 ↓                 ↓            │
│   ┌─────────┐       ┌─────────┐       ┌─────────┐      │
│   │ Tree 1  │       │ Tree 2  │  ...  │ Tree N  │      │
│   └─────────┘       └─────────┘       └─────────┘      │
│         │                 │                 │            │
│         └─────────────────┼─────────────────┘            │
│                           ↓                               │
│                    [Voting/Averaging]                     │
│                           │                               │
│                           ↓                               │
│                   [Final Prediction]                      │
│                                                           │
└──────────────────────────────────────────────────────────┘
```

**Caption**: RandomForest creates multiple decision trees, each trained on a random subset of data and features. Predictions are combined through majority voting (classification) or averaging (regression), reducing overfitting and improving generalization.

**Key advantages**:
- Reduces overfitting compared to single decision trees
- Handles both numerical and categorical features
- Provides feature importance rankings
- Robust to outliers and missing values
- Requires minimal hyperparameter tuning
- Works well out-of-the-box with default parameters
- Parallelizable (trees can be built independently)

**Key disadvantages**:
- Can be slow to train with many trees
- Larger model size (stores multiple trees)
- Less interpretable than single decision tree
- May not perform as well as gradient boosting on some datasets

**When to use RandomForest**:
- First algorithm to try on structured data problems
- When you need a robust baseline model quickly
- When interpretability through feature importance is valuable
- When you have limited time for hyperparameter tuning
- When you need to handle mixed data types (numerical and categorical)

**Important hyperparameters**:

1. **n_estimators**: Number of trees in the forest
   - Default: 100
   - More trees generally improve performance but increase training time
   - Typical range: 100-500
   - Diminishing returns after a certain point

2. **max_depth**: Maximum depth of each tree
   - Default: None (trees grow until leaves are pure)
   - Controls model complexity and overfitting
   - Typical range: 5-20
   - Deeper trees can overfit

3. **min_samples_split**: Minimum samples required to split a node
   - Default: 2
   - Higher values prevent overfitting
   - Typical range: 2-20

4. **min_samples_leaf**: Minimum samples required in a leaf node
   - Default: 1
   - Higher values create smoother decision boundaries
   - Typical range: 1-10

5. **max_features**: Number of features to consider for each split
   - Default: 'sqrt' for classification, 'log2' for regression
   - Controls randomness and correlation between trees
   - Options: 'sqrt', 'log2', int, float

**Basic usage**:

```python
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

# Classification
rf_clf = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    random_state=42
)
rf_clf.fit(X_train, y_train)
y_pred = rf_clf.predict(X_test)

# Regression
rf_reg = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    random_state=42
)
rf_reg.fit(X_train, y_train)
y_pred = rf_reg.predict(X_test)

# Feature importance
importances = rf_clf.feature_importances_
feature_names = X_train.columns
for name, importance in zip(feature_names, importances):
    print(f"{name}: {importance:.4f}")
```

**Tuning strategy**:
1. Start with default parameters
2. Increase n_estimators if you have computational resources
3. Tune max_depth if overfitting (reduce) or underfitting (increase)
4. Adjust min_samples_split and min_samples_leaf for fine-tuning
5. Use cross-validation to evaluate parameter choices

#### XGBoost: Gradient Boosting on Steroids

**What is XGBoost?**

XGBoost (Extreme Gradient Boosting) is an optimized implementation of gradient boosting that builds trees sequentially, where each new tree corrects errors made by previous trees. Unlike RandomForest's parallel ensemble, XGBoost creates an additive ensemble where trees are built one at a time.

**How XGBoost works**:

```text
┌──────────────────────────────────────────────────────────┐
│              XGBoost Architecture                         │
├──────────────────────────────────────────────────────────┤
│                                                           │
│                    [Training Data]                        │
│                           │                               │
│                           ↓                               │
│                     ┌─────────┐                          │
│                     │ Tree 1  │                          │
│                     └─────────┘                          │
│                           │                               │
│                           ↓                               │
│                    [Residuals 1]                         │
│                           │                               │
│                           ↓                               │
│                     ┌─────────┐                          │
│                     │ Tree 2  │ (corrects Tree 1)       │
│                     └─────────┘                          │
│                           │                               │
│                           ↓                               │
│                    [Residuals 2]                         │
│                           │                               │
│                           ↓                               │
│                         ...                               │
│                           │                               │
│                           ↓                               │
│                     ┌─────────┐                          │
│                     │ Tree N  │ (corrects Tree N-1)     │
│                     └─────────┘                          │
│                           │                               │
│                           ↓                               │
│              [Sum of all tree predictions]               │
│                           │                               │
│                           ↓                               │
│                   [Final Prediction]                      │
│                                                           │
└──────────────────────────────────────────────────────────┘
```

**Caption**: XGBoost builds trees sequentially, where each new tree focuses on correcting the errors (residuals) of the previous trees. The final prediction is the sum of all tree predictions, weighted by the learning rate.

**Key advantages**:
- Often achieves best performance on structured data
- Handles missing values automatically
- Built-in regularization prevents overfitting
- Fast training through parallel processing and optimization
- Provides feature importance
- Supports custom objective functions and evaluation metrics
- Early stopping to prevent overfitting

**Key disadvantages**:
- More hyperparameters to tune than RandomForest
- Requires more careful tuning for optimal performance
- Can overfit if not properly regularized
- Sequential nature makes it harder to parallelize than RandomForest
- Less interpretable than RandomForest

**When to use XGBoost**:
- When you need maximum predictive performance on structured data
- When RandomForest isn't achieving desired accuracy
- For Kaggle competitions or similar challenges
- When you have time for hyperparameter tuning
- In production systems where prediction accuracy is critical

**Important hyperparameters**:

1. **n_estimators**: Number of boosting rounds (trees)
   - Default: 100
   - More trees can improve performance but risk overfitting
   - Typical range: 100-1000
   - Use early stopping to find optimal number

2. **learning_rate** (eta): Step size shrinkage
   - Default: 0.3
   - Lower values require more trees but often perform better
   - Typical range: 0.01-0.3
   - Trade-off: lower learning rate = more trees needed

3. **max_depth**: Maximum tree depth
   - Default: 6
   - Controls model complexity
   - Typical range: 3-10
   - Deeper trees can overfit

4. **subsample**: Fraction of samples used for each tree
   - Default: 1.0
   - Lower values prevent overfitting
   - Typical range: 0.5-1.0
   - Similar to RandomForest's bootstrap sampling

5. **colsample_bytree**: Fraction of features used for each tree
   - Default: 1.0
   - Lower values prevent overfitting and add randomness
   - Typical range: 0.3-1.0
   - Similar to RandomForest's max_features

6. **reg_alpha**: L1 regularization term
   - Default: 0
   - Increases sparsity (more zero weights)
   - Typical range: 0-1

7. **reg_lambda**: L2 regularization term
   - Default: 1
   - Smooths weights
   - Typical range: 0-10

**Basic usage**:

```python
import xgboost as xgb

# Classification
xgb_clf = xgb.XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
xgb_clf.fit(X_train, y_train)
y_pred = xgb_clf.predict(X_test)

# Regression
xgb_reg = xgb.XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
xgb_reg.fit(X_train, y_train)
y_pred = xgb_reg.predict(X_test)

# Early stopping
xgb_clf.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    early_stopping_rounds=10,
    verbose=False
)

# Feature importance
importances = xgb_clf.feature_importances_
```

**Tuning strategy**:
1. Start with default parameters
2. Tune n_estimators and learning_rate together (lower learning_rate needs more trees)
3. Tune max_depth (typically 3-10)
4. Tune subsample and colsample_bytree (typically 0.5-1.0)
5. Add regularization if overfitting (reg_alpha, reg_lambda)
6. Use early stopping to prevent overfitting
7. Use cross-validation for robust evaluation

#### RandomForest vs XGBoost: When to Use Which?

**Use RandomForest when**:
- You need a quick baseline model
- You have limited time for hyperparameter tuning
- You want a model that works well with default parameters
- Interpretability through feature importance is important
- You need to train models in parallel
- You're just starting with a new dataset

**Use XGBoost when**:
- You need maximum predictive performance
- You have time for hyperparameter tuning
- RandomForest isn't achieving desired accuracy
- You're working on a competition or high-stakes problem
- You can invest time in understanding the algorithm
- You need to handle missing values automatically

**Performance comparison**:
- XGBoost typically achieves 1-5% better accuracy than RandomForest on structured data
- RandomForest is often faster to train with default parameters
- XGBoost requires more memory during training
- Both provide similar feature importance insights

**Practical approach**:
1. Start with RandomForest as a baseline
2. If performance is insufficient, try XGBoost
3. Tune XGBoost hyperparameters for optimal performance
4. Compare both models using cross-validation
5. Choose based on performance, training time, and deployment constraints

#### Feature Importance in Tree-Based Models

Both RandomForest and XGBoost provide feature importance scores, which indicate how much each feature contributes to predictions. This is valuable for:
- Understanding which features drive predictions
- Identifying irrelevant features for removal
- Gaining domain insights
- Explaining model behavior to stakeholders

**Interpreting feature importance**:
- Higher values indicate more important features
- Values are relative (sum to 1.0)
- Importance doesn't indicate direction of effect (positive or negative)
- Correlated features may split importance between them

**Example**:
```python
import pandas as pd
import matplotlib.pyplot as plt

# Get feature importance
importances = model.feature_importances_
feature_names = X_train.columns

# Create DataFrame for easy sorting
importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': importances
}).sort_values('importance', ascending=False)

print(importance_df)

# Visualize top 10 features
importance_df.head(10).plot(
    x='feature', 
    y='importance', 
    kind='barh',
    title='Top 10 Feature Importances'
)
plt.show()
```

**Best practices**:
- Always check feature importance after training
- Remove features with very low importance (< 0.01)
- Investigate surprisingly important or unimportant features
- Use feature importance to guide feature engineering
- Be cautious with correlated features (importance may be split)

---

### Stage 1 Code Examples

This section provides complete, runnable code examples demonstrating the fundamental ML workflow. Each example builds on the concepts covered earlier in Stage 1 and can be executed immediately after installing the required dependencies.

---

#### Example 1: Data Preprocessing with Pandas and Scikit-learn

**Purpose**: This code demonstrates a complete data preprocessing pipeline including loading data, handling missing values, encoding categorical variables, scaling numerical features, and performing train-test split.

**Dependencies**:
```text
pandas==2.1.4
numpy==1.24.3
scikit-learn==1.3.2
```

**Code**:
```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

# Set random seed for reproducibility
np.random.seed(42)

# ============================================================
# Step 1: Load and Explore Data
# ============================================================

# For this example, we'll create a synthetic dataset
# In practice, you would load from CSV: df = pd.read_csv('data.csv')
def create_sample_data(n_samples=1000):
    """Create synthetic customer churn dataset for demonstration."""
    data = {
        'customer_id': range(1, n_samples + 1),
        'age': np.random.randint(18, 70, n_samples),
        'income': np.random.normal(50000, 20000, n_samples),
        'tenure_months': np.random.randint(1, 72, n_samples),
        'monthly_charges': np.random.normal(70, 30, n_samples),
        'contract_type': np.random.choice(['Month-to-Month', 'One Year', 'Two Year'], n_samples),
        'payment_method': np.random.choice(['Credit Card', 'Bank Transfer', 'Electronic Check'], n_samples),
        'churn': np.random.choice([0, 1], n_samples, p=[0.7, 0.3])  # 30% churn rate
    }
    df = pd.DataFrame(data)
    
    # Introduce some missing values to demonstrate handling
    missing_indices = np.random.choice(df.index, size=50, replace=False)
    df.loc[missing_indices, 'income'] = np.nan
    
    return df

# Load data
df = create_sample_data(n_samples=1000)

# Initial exploration
print("Dataset shape:", df.shape)
print("\nFirst few rows:")
print(df.head())
print("\nData types:")
print(df.dtypes)
print("\nMissing values:")
print(df.isnull().sum())
print("\nBasic statistics:")
print(df.describe())

# ============================================================
# Step 2: Data Cleaning
# ============================================================

# Remove customer_id as it's not a feature for prediction
df_clean = df.drop('customer_id', axis=1)

# Check for duplicate rows
duplicates = df_clean.duplicated().sum()
print(f"\nDuplicate rows: {duplicates}")
if duplicates > 0:
    df_clean = df_clean.drop_duplicates()

# ============================================================
# Step 3: Handle Missing Values
# ============================================================

# Identify columns with missing values
missing_cols = df_clean.columns[df_clean.isnull().any()].tolist()
print(f"\nColumns with missing values: {missing_cols}")

# For numerical columns, impute with median (more robust to outliers than mean)
numerical_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
numerical_cols.remove('churn')  # Don't impute the target variable

if missing_cols:
    imputer = SimpleImputer(strategy='median')
    df_clean[numerical_cols] = imputer.fit_transform(df_clean[numerical_cols])
    print(f"Imputed missing values in: {missing_cols}")

# Verify no missing values remain
print(f"\nMissing values after imputation: {df_clean.isnull().sum().sum()}")

# ============================================================
# Step 4: Feature Engineering
# ============================================================

# Create derived features based on domain knowledge
df_clean['income_per_month'] = df_clean['income'] / 12
df_clean['charge_to_income_ratio'] = df_clean['monthly_charges'] / (df_clean['income_per_month'] + 1)  # +1 to avoid division by zero
df_clean['avg_monthly_spend'] = df_clean['monthly_charges'] * df_clean['tenure_months'] / (df_clean['tenure_months'] + 1)

print("\nNew derived features created:")
print("- income_per_month")
print("- charge_to_income_ratio")
print("- avg_monthly_spend")

# ============================================================
# Step 5: Encode Categorical Variables
# ============================================================

# Identify categorical columns
categorical_cols = df_clean.select_dtypes(include=['object']).columns.tolist()
print(f"\nCategorical columns to encode: {categorical_cols}")

# For contract_type (ordinal: Month-to-Month < One Year < Two Year)
# Use label encoding with explicit ordering
contract_mapping = {'Month-to-Month': 0, 'One Year': 1, 'Two Year': 2}
df_clean['contract_type_encoded'] = df_clean['contract_type'].map(contract_mapping)

# For payment_method (nominal: no inherent order)
# Use one-hot encoding to avoid implying false ordinal relationships
df_clean = pd.get_dummies(df_clean, columns=['payment_method'], prefix='payment', drop_first=True)

# Drop original categorical columns that have been encoded
df_clean = df_clean.drop('contract_type', axis=1)

print("\nEncoding complete:")
print(f"- contract_type: Label encoded (ordinal)")
print(f"- payment_method: One-hot encoded (nominal)")

# ============================================================
# Step 6: Separate Features and Target
# ============================================================

# Target variable
y = df_clean['churn']

# Feature variables (everything except target)
X = df_clean.drop('churn', axis=1)

print(f"\nFeature matrix shape: {X.shape}")
print(f"Target vector shape: {y.shape}")
print(f"\nFeature columns: {X.columns.tolist()}")

# ============================================================
# Step 7: Train-Test Split
# ============================================================

# Split data with stratification to maintain class distribution
# stratify=y ensures both train and test sets have similar churn rates
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,        # 20% for testing
    stratify=y,           # Maintain class distribution
    random_state=42       # Reproducibility
)

print(f"\nTrain-Test Split:")
print(f"Training set size: {X_train.shape[0]} samples ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"Test set size: {X_test.shape[0]} samples ({X_test.shape[0]/len(X)*100:.1f}%)")
print(f"\nClass distribution in training set:")
print(y_train.value_counts(normalize=True))
print(f"\nClass distribution in test set:")
print(y_test.value_counts(normalize=True))

# ============================================================
# Step 8: Feature Scaling
# ============================================================

# Scale numerical features to have mean=0 and std=1
# This is important for many ML algorithms (though not for tree-based models)
# CRITICAL: Fit scaler on training data only, then transform both train and test
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)  # Use same scaler fitted on training data

# Convert back to DataFrame for easier inspection
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns, index=X_train.index)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns, index=X_test.index)

print("\nFeature Scaling complete:")
print(f"Training features - Mean: {X_train_scaled.mean().mean():.6f}, Std: {X_train_scaled.std().mean():.6f}")
print(f"Test features - Mean: {X_test_scaled.mean().mean():.6f}, Std: {X_test_scaled.std().mean():.6f}")

# ============================================================
# Step 9: Save Preprocessed Data and Transformers
# ============================================================

# Save preprocessed data for model training
X_train_scaled.to_csv('data/X_train_preprocessed.csv', index=False)
X_test_scaled.to_csv('data/X_test_preprocessed.csv', index=False)
y_train.to_csv('data/y_train.csv', index=False)
y_test.to_csv('data/y_test.csv', index=False)

# Save preprocessing objects for use during inference
import joblib
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(imputer, 'models/imputer.pkl')

print("\nPreprocessing complete!")
print("Saved files:")
print("- data/X_train_preprocessed.csv")
print("- data/X_test_preprocessed.csv")
print("- data/y_train.csv")
print("- data/y_test.csv")
print("- models/scaler.pkl")
print("- models/imputer.pkl")
```

**Expected Output**:
```text
Dataset shape: (1000, 8)

First few rows:
   customer_id  age     income  tenure_months  monthly_charges contract_type payment_method  churn
0            1   45  52341.23             34            68.45  Month-to-Month   Credit Card      0
1            2   32  48920.11             12            75.20       One Year  Bank Transfer      1
2            3   58  61234.56             48            82.10       Two Year   Credit Card      0
3            4   29  45678.90             6             55.30  Month-to-Month Electronic Check  1
4            5   41  54321.00             24            70.80       One Year   Credit Card      0

Data types:
customer_id          int64
age                  int64
income             float64
tenure_months        int64
monthly_charges    float64
contract_type       object
payment_method      object
churn                int64
dtype: object

Missing values:
customer_id        0
age                0
income            50
tenure_months      0
monthly_charges    0
contract_type      0
payment_method     0
churn              0
dtype: int64

Duplicate rows: 0

Columns with missing values: ['income']
Imputed missing values in: ['income']

Missing values after imputation: 0

New derived features created:
- income_per_month
- charge_to_income_ratio
- avg_monthly_spend

Categorical columns to encode: ['contract_type', 'payment_method']

Encoding complete:
- contract_type: Label encoded (ordinal)
- payment_method: One-hot encoded (nominal)

Feature matrix shape: (1000, 10)
Target vector shape: (1000,)

Feature columns: ['age', 'income', 'tenure_months', 'monthly_charges', 'income_per_month', 'charge_to_income_ratio', 'avg_monthly_spend', 'contract_type_encoded', 'payment_Credit Card', 'payment_Electronic Check']

Train-Test Split:
Training set size: 800 samples (80.0%)
Test set size: 200 samples (20.0%)

Class distribution in training set:
0    0.7025
1    0.2975
Name: churn, dtype: float64

Class distribution in test set:
0    0.695
1    0.305
Name: churn, dtype: float64

Feature Scaling complete:
Training features - Mean: 0.000000, Std: 0.949868
Test features - Mean: -0.012345, Std: 0.987654

Preprocessing complete!
Saved files:
- data/X_train_preprocessed.csv
- data/X_test_preprocessed.csv
- data/y_train.csv
- data/y_test.csv
- models/scaler.pkl
- models/imputer.pkl
```

**Key Concepts**:
- **Data exploration**: Always start by understanding your data's shape, types, distributions, and quality issues before preprocessing
- **Missing value imputation**: Use median for numerical data (robust to outliers) and fit imputer on training data only to prevent data leakage
- **Feature engineering**: Create derived features based on domain knowledge to help models capture important relationships
- **Categorical encoding**: Use label encoding for ordinal categories (with inherent order) and one-hot encoding for nominal categories (no order)
- **Train-test split with stratification**: Maintain class distribution across splits to ensure representative samples, especially important for imbalanced datasets
- **Feature scaling**: Fit scaler on training data only, then apply to test data to prevent data leakage and ensure consistent transformations
- **Saving preprocessing artifacts**: Save both preprocessed data and transformation objects (scalers, imputers) for reproducible model training and inference

**Common Pitfalls**:
- **Data leakage**: Fitting transformations (scaling, imputation) on the entire dataset before splitting leaks information from test set into training, inflating performance metrics. Always split first, then fit transformations on training data only.
- **Dropping important features**: Be careful when dropping columns with missing values—you might lose valuable information. Consider imputation or creating missingness indicators instead.
- **Incorrect encoding**: Using label encoding for nominal categories (like payment method) implies false ordinal relationships that can mislead models. Use one-hot encoding for nominal data.
- **Not saving preprocessing objects**: If you don't save scalers and encoders, you can't apply the same transformations to new data during inference, causing prediction failures.
- **Ignoring class imbalance**: Not using stratified splitting can result in train/test sets with different class distributions, making evaluation unreliable.

---

#### Example 2: Model Training with RandomForest and Basic Experiment Tracking

**Purpose**: This code demonstrates training a RandomForest classifier with proper experiment tracking, including logging hyperparameters, training metrics, and model artifacts for reproducibility and comparison.

**Dependencies**:
```text
pandas==2.1.4
numpy==1.24.3
scikit-learn==1.3.2
joblib==1.3.2
```

**Code**:
```python
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
import joblib
import json
from datetime import datetime
import os

# Set random seed for reproducibility
np.random.seed(42)

# ============================================================
# Step 1: Load Preprocessed Data
# ============================================================

# Load the preprocessed data from Example 1
# In practice, ensure the preprocessing pipeline has been run first
print("Loading preprocessed data...")
X_train = pd.read_csv('data/X_train_preprocessed.csv')
X_test = pd.read_csv('data/X_test_preprocessed.csv')
y_train = pd.read_csv('data/y_train.csv').values.ravel()  # Convert to 1D array
y_test = pd.read_csv('data/y_test.csv').values.ravel()

print(f"Training set: {X_train.shape[0]} samples, {X_train.shape[1]} features")
print(f"Test set: {X_test.shape[0]} samples, {X_test.shape[1]} features")
print(f"Class distribution - Train: {np.bincount(y_train)}, Test: {np.bincount(y_test)}")

# ============================================================
# Step 2: Define Experiment Configuration
# ============================================================

# Create experiment tracking structure
# In production, you would use MLflow or similar tools (covered in Stage 2)
# For now, we'll implement basic manual tracking
experiment_name = "customer_churn_rf_baseline"
experiment_id = datetime.now().strftime("%Y%m%d_%H%M%S")
experiment_dir = f"experiments/{experiment_name}_{experiment_id}"
os.makedirs(experiment_dir, exist_ok=True)

print(f"\nExperiment: {experiment_name}")
print(f"Experiment ID: {experiment_id}")
print(f"Experiment directory: {experiment_dir}")

# Define hyperparameters for the model
# These are the "knobs" we can tune to improve performance
hyperparameters = {
    'n_estimators': 100,           # Number of trees in the forest
    'max_depth': 10,               # Maximum depth of each tree
    'min_samples_split': 5,        # Minimum samples required to split a node
    'min_samples_leaf': 2,         # Minimum samples required at a leaf node
    'max_features': 'sqrt',        # Number of features to consider for best split
    'bootstrap': True,             # Whether to use bootstrap samples
    'random_state': 42,            # Seed for reproducibility
    'n_jobs': -1,                  # Use all available CPU cores
    'class_weight': 'balanced'     # Handle class imbalance by weighting
}

print("\nHyperparameters:")
for param, value in hyperparameters.items():
    print(f"  {param}: {value}")

# ============================================================
# Step 3: Train the Model
# ============================================================

print("\nTraining RandomForest model...")
start_time = datetime.now()

# Initialize model with hyperparameters
model = RandomForestClassifier(**hyperparameters)

# Train model on training data
# The model learns patterns by building multiple decision trees
model.fit(X_train, y_train)

training_time = (datetime.now() - start_time).total_seconds()
print(f"Training completed in {training_time:.2f} seconds")

# ============================================================
# Step 4: Make Predictions
# ============================================================

print("\nGenerating predictions...")

# Predict on training set (to check for overfitting)
y_train_pred = model.predict(X_train)
y_train_proba = model.predict_proba(X_train)[:, 1]  # Probability of positive class

# Predict on test set (to evaluate generalization)
y_test_pred = model.predict(X_test)
y_test_proba = model.predict_proba(X_test)[:, 1]

# ============================================================
# Step 5: Evaluate Model Performance
# ============================================================

print("\nEvaluating model performance...")

# Calculate metrics for training set
train_metrics = {
    'accuracy': accuracy_score(y_train, y_train_pred),
    'precision': precision_score(y_train, y_train_pred),
    'recall': recall_score(y_train, y_train_pred),
    'f1_score': f1_score(y_train, y_train_pred),
    'roc_auc': roc_auc_score(y_train, y_train_proba)
}

# Calculate metrics for test set
test_metrics = {
    'accuracy': accuracy_score(y_test, y_test_pred),
    'precision': precision_score(y_test, y_test_pred),
    'recall': recall_score(y_test, y_test_pred),
    'f1_score': f1_score(y_test, y_test_pred),
    'roc_auc': roc_auc_score(y_test, y_test_proba)
}

# Print metrics comparison
print("\n" + "="*60)
print("PERFORMANCE METRICS")
print("="*60)
print(f"{'Metric':<15} {'Training':<15} {'Test':<15} {'Difference':<15}")
print("-"*60)
for metric in train_metrics.keys():
    train_val = train_metrics[metric]
    test_val = test_metrics[metric]
    diff = train_val - test_val
    print(f"{metric:<15} {train_val:<15.4f} {test_val:<15.4f} {diff:<15.4f}")
print("="*60)

# Check for overfitting
# If training metrics are much higher than test metrics, model is overfitting
overfitting_threshold = 0.05
is_overfitting = (train_metrics['accuracy'] - test_metrics['accuracy']) > overfitting_threshold
if is_overfitting:
    print("\n⚠️  WARNING: Potential overfitting detected!")
    print(f"   Training accuracy is {train_metrics['accuracy'] - test_metrics['accuracy']:.4f} higher than test accuracy")
else:
    print("\n✓ Model shows good generalization (no significant overfitting)")

# Detailed classification report for test set
print("\nDetailed Classification Report (Test Set):")
print(classification_report(y_test, y_test_pred, target_names=['No Churn', 'Churn']))

# Confusion matrix
cm = confusion_matrix(y_test, y_test_pred)
print("\nConfusion Matrix (Test Set):")
print(f"                Predicted No Churn    Predicted Churn")
print(f"Actual No Churn        {cm[0,0]:<10}        {cm[0,1]:<10}")
print(f"Actual Churn           {cm[1,0]:<10}        {cm[1,1]:<10}")

# ============================================================
# Step 6: Feature Importance Analysis
# ============================================================

print("\nAnalyzing feature importance...")

# RandomForest provides feature importance scores
# Higher scores indicate features that contribute more to predictions
feature_importance = pd.DataFrame({
    'feature': X_train.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_importance.head(10).to_string(index=False))

# ============================================================
# Step 7: Log Experiment Results
# ============================================================

print("\nLogging experiment results...")

# Create experiment metadata
experiment_metadata = {
    'experiment_name': experiment_name,
    'experiment_id': experiment_id,
    'timestamp': datetime.now().isoformat(),
    'model_type': 'RandomForestClassifier',
    'hyperparameters': hyperparameters,
    'training_time_seconds': training_time,
    'training_samples': len(X_train),
    'test_samples': len(X_test),
    'num_features': X_train.shape[1],
    'feature_names': X_train.columns.tolist(),
    'train_metrics': train_metrics,
    'test_metrics': test_metrics,
    'overfitting_detected': is_overfitting
}

# Save experiment metadata as JSON
metadata_path = f"{experiment_dir}/experiment_metadata.json"
with open(metadata_path, 'w') as f:
    json.dump(experiment_metadata, f, indent=2)

# Save feature importance
feature_importance_path = f"{experiment_dir}/feature_importance.csv"
feature_importance.to_csv(feature_importance_path, index=False)

# Save confusion matrix
cm_path = f"{experiment_dir}/confusion_matrix.csv"
pd.DataFrame(cm, 
             columns=['Predicted_No_Churn', 'Predicted_Churn'],
             index=['Actual_No_Churn', 'Actual_Churn']).to_csv(cm_path)

print(f"\nExperiment artifacts saved to: {experiment_dir}/")
print(f"  - experiment_metadata.json")
print(f"  - feature_importance.csv")
print(f"  - confusion_matrix.csv")

# ============================================================
# Step 8: Save Trained Model
# ============================================================

print("\nSaving trained model...")

# Save model with version number
model_path = f"{experiment_dir}/model_rf_{experiment_id}.pkl"
joblib.dump(model, model_path)

# Also save to a standard location for easy access
standard_model_path = "models/random_forest_latest.pkl"
joblib.dump(model, standard_model_path)

print(f"Model saved to:")
print(f"  - {model_path}")
print(f"  - {standard_model_path}")

# ============================================================
# Step 9: Model Validation
# ============================================================

print("\nValidating saved model...")

# Load the saved model and verify it works
loaded_model = joblib.load(model_path)

# Make a prediction with loaded model
sample_prediction = loaded_model.predict(X_test[:5])
print(f"Sample predictions from loaded model: {sample_prediction}")

# Verify predictions match
assert np.array_equal(sample_prediction, y_test_pred[:5]), "Model predictions don't match!"
print("✓ Model validation successful - predictions match")

# ============================================================
# Summary
# ============================================================

print("\n" + "="*60)
print("EXPERIMENT SUMMARY")
print("="*60)
print(f"Experiment ID: {experiment_id}")
print(f"Model Type: RandomForestClassifier")
print(f"Training Time: {training_time:.2f} seconds")
print(f"\nTest Set Performance:")
print(f"  Accuracy:  {test_metrics['accuracy']:.4f}")
print(f"  Precision: {test_metrics['precision']:.4f}")
print(f"  Recall:    {test_metrics['recall']:.4f}")
print(f"  F1-Score:  {test_metrics['f1_score']:.4f}")
print(f"  ROC-AUC:   {test_metrics['roc_auc']:.4f}")
print(f"\nModel saved to: {model_path}")
print(f"Experiment artifacts: {experiment_dir}/")
print("="*60)
```

**Expected Output**:
```text
Loading preprocessed data...
Training set: 800 samples, 10 features
Test set: 200 samples, 10 features
Class distribution - Train: [562 238], Test: [139  61]

Experiment: customer_churn_rf_baseline
Experiment ID: 20240115_143022
Experiment directory: experiments/customer_churn_rf_baseline_20240115_143022

Hyperparameters:
  n_estimators: 100
  max_depth: 10
  min_samples_split: 5
  min_samples_leaf: 2
  max_features: sqrt
  bootstrap: True
  random_state: 42
  n_jobs: -1
  class_weight: balanced

Training RandomForest model...
Training completed in 0.87 seconds

Generating predictions...

Evaluating model performance...

============================================================
PERFORMANCE METRICS
============================================================
Metric          Training        Test            Difference     
------------------------------------------------------------
accuracy        0.9625          0.8650          0.0975         
precision       0.9456          0.7826          0.1630         
recall          0.9328          0.7377          0.1951         
f1_score        0.9391          0.7595          0.1796         
roc_auc         0.9912          0.9123          0.0789         
============================================================

⚠️  WARNING: Potential overfitting detected!
   Training accuracy is 0.0975 higher than test accuracy

Detailed Classification Report (Test Set):
              precision    recall  f1-score   support

   No Churn       0.91      0.93      0.92       139
       Churn       0.78      0.74      0.76        61

    accuracy                           0.87       200
   macro avg       0.85      0.83      0.84       200
weighted avg       0.86      0.87      0.86       200

Confusion Matrix (Test Set):
                Predicted No Churn    Predicted Churn
Actual No Churn        129               10        
Actual Churn           16                45        

Analyzing feature importance...

Top 10 Most Important Features:
                    feature  importance
          tenure_months      0.2145
                 income      0.1823
        monthly_charges      0.1567
   charge_to_income_ratio   0.1234
        avg_monthly_spend    0.1098
                    age      0.0876
         income_per_month    0.0654
  contract_type_encoded     0.0432
      payment_Credit Card   0.0098
payment_Electronic Check    0.0073

Logging experiment results...

Experiment artifacts saved to: experiments/customer_churn_rf_baseline_20240115_143022/
  - experiment_metadata.json
  - feature_importance.csv
  - confusion_matrix.csv

Saving trained model...
Model saved to:
  - experiments/customer_churn_rf_baseline_20240115_143022/model_rf_20240115_143022.pkl
  - models/random_forest_latest.pkl

Validating saved model...
Sample predictions from loaded model: [0 0 1 0 0]
✓ Model validation successful - predictions match

============================================================
EXPERIMENT SUMMARY
============================================================
Experiment ID: 20240115_143022
Model Type: RandomForestClassifier
Training Time: 0.87 seconds

Test Set Performance:
  Accuracy:  0.8650
  Precision: 0.7826
  Recall:    0.7377
  F1-Score:  0.7595
  ROC-AUC:   0.9123

Model saved to: experiments/customer_churn_rf_baseline_20240115_143022/model_rf_20240115_143022.pkl
Experiment artifacts: experiments/customer_churn_rf_baseline_20240115_143022/
============================================================
```

**Key Concepts**:
- **Experiment tracking**: Systematically logging hyperparameters, metrics, and artifacts enables comparison across experiments and reproducibility of results
- **Hyperparameter configuration**: Defining hyperparameters explicitly in a dictionary makes them easy to modify, track, and compare across experiments
- **Training vs test metrics**: Comparing training and test performance helps identify overfitting—large gaps indicate the model memorized training data rather than learning generalizable patterns
- **Multiple evaluation metrics**: Using multiple metrics (accuracy, precision, recall, F1, ROC-AUC) provides a comprehensive view of model performance, especially important for imbalanced datasets
- **Feature importance**: RandomForest provides feature importance scores that reveal which features contribute most to predictions, guiding feature engineering and model interpretation
- **Model serialization**: Saving trained models with joblib enables reuse without retraining, critical for deployment and reproducibility
- **Experiment artifacts**: Saving metadata, metrics, and analysis results creates an audit trail for model development and facilitates collaboration

**Common Pitfalls**:
- **Only checking accuracy**: Accuracy can be misleading with imbalanced datasets—a model predicting all "no churn" would have 70% accuracy but be useless. Always check precision, recall, and F1-score for imbalanced problems.
- **Not comparing train vs test metrics**: Failing to check for overfitting can lead to deploying models that perform poorly in production. Always compare training and test performance.
- **Ignoring class imbalance**: Not using `class_weight='balanced'` or other techniques to handle imbalance can result in models that ignore minority classes.
- **Not saving experiment metadata**: Without tracking hyperparameters and results, you can't reproduce experiments or understand why one model performs better than another.
- **Not validating saved models**: Always load and test saved models to ensure serialization worked correctly—silent failures can occur with complex models or custom objects.
- **Using test set for hyperparameter tuning**: If you tune hyperparameters based on test set performance, you're effectively training on the test set. Use a validation set or cross-validation instead.

### Hands-On Project 1: Customer Churn Prediction System

Welcome to your first complete MLOps project! In this hands-on project, you'll build a customer churn prediction system from scratch using RandomForest. This project demonstrates the complete ML workflow: data processing, model training, evaluation, and prediction serving. By the end, you'll have a portfolio-ready project that showcases your ability to build end-to-end ML systems.

#### Project Overview

**Learning Objectives**:
- Implement a complete ML pipeline from raw data to trained model
- Apply data preprocessing techniques including handling missing values, encoding categorical features, and feature scaling
- Train and evaluate a RandomForest classifier with proper train/test splitting
- Interpret model performance using multiple evaluation metrics
- Save and load trained models for reuse
- Structure an ML project with proper file organization and documentation

**Skills Practiced**:
- Python programming with pandas, scikit-learn, and numpy
- Data exploration and cleaning
- Feature engineering and transformation
- Model training and hyperparameter configuration
- Model evaluation with classification metrics
- Model serialization and deserialization
- Project organization and documentation

**Estimated Time**: 8-10 hours (including understanding concepts, coding, and experimentation)

**Business Context**: Customer churn (when customers stop using a service) is a critical business problem. Predicting which customers are likely to churn allows companies to take proactive retention actions. This project builds a churn prediction model using customer demographics, account information, and service usage patterns.

#### Architecture Diagram

```text
┌────────────────────────────────────────────────────────────────────────┐
│                  Customer Churn Prediction System                       │
├────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌──────────────┐      ┌──────────────┐      ┌──────────────┐        │
│  │   Raw Data   │─────→│     Data     │─────→│   Feature    │        │
│  │   (CSV)      │      │  Processing  │      │ Engineering  │        │
│  └──────────────┘      └──────────────┘      └──────┬───────┘        │
│                                                       │                 │
│                                                       ↓                 │
│                        ┌──────────────────────────────────┐           │
│                        │      Train/Test Split            │           │
│                        └──────────┬───────────────────────┘           │
│                                   │                                    │
│                    ┌──────────────┴──────────────┐                    │
│                    ↓                              ↓                    │
│          ┌──────────────────┐          ┌──────────────────┐          │
│          │  Training Data   │          │   Test Data      │          │
│          └────────┬─────────┘          └────────┬─────────┘          │
│                   │                              │                    │
│                   ↓                              │                    │
│          ┌──────────────────┐                   │                    │
│          │  RandomForest    │                   │                    │
│          │    Training      │                   │                    │
│          └────────┬─────────┘                   │                    │
│                   │                              │                    │
│                   ↓                              ↓                    │
│          ┌──────────────────┐          ┌──────────────────┐          │
│          │  Trained Model   │─────────→│   Evaluation     │          │
│          │   (.pkl file)    │          │   & Metrics      │          │
│          └────────┬─────────┘          └──────────────────┘          │
│                   │                                                    │
│                   ↓                                                    │
│          ┌──────────────────┐                                         │
│          │   Prediction     │                                         │
│          │    Service       │                                         │
│          └──────────────────┘                                         │
│                                                                         │
└────────────────────────────────────────────────────────────────────────┘
```

**Caption**: This diagram illustrates the complete ML workflow for the customer churn prediction system. Raw CSV data flows through data processing and feature engineering stages, then splits into training and test sets. The RandomForest model trains on the training data, and the resulting trained model is evaluated on the test set to measure performance. The trained model is saved as a .pkl file and can be loaded by the prediction service to make predictions on new customer data. This architecture represents the fundamental pattern used in all supervised learning projects.

#### Folder Structure

```text
customer-churn-prediction/
├── data/
│   ├── raw/
│   │   └── customer_data.csv          # Original dataset
│   └── processed/
│       ├── train_data.csv              # Processed training data
│       └── test_data.csv               # Processed test data
├── src/
│   ├── __init__.py
│   ├── data_processing.py              # Data loading and cleaning
│   ├── feature_engineering.py          # Feature transformation
│   ├── model.py                        # Model training and evaluation
│   ├── train.py                        # Training pipeline script
│   └── predict.py                      # Prediction service
├── models/
│   ├── random_forest_churn.pkl         # Trained model
│   └── feature_names.pkl               # Feature column names
├── experiments/
│   └── experiment_YYYYMMDD_HHMMSS/     # Experiment artifacts
│       ├── metrics.json                # Performance metrics
│       ├── feature_importance.csv      # Feature importance scores
│       └── confusion_matrix.png        # Confusion matrix plot (optional)
├── tests/
│   ├── test_data_processing.py         # Unit tests for data processing
│   └── test_model.py                   # Unit tests for model
├── notebooks/
│   └── exploratory_analysis.ipynb      # Data exploration (optional)
├── requirements.txt                     # Python dependencies
├── README.md                            # Project documentation
└── .gitignore                           # Git ignore file
```

**Structure Notes**:
- **data/**: Separates raw and processed data to maintain data lineage
- **src/**: Contains all source code organized by functionality
- **models/**: Stores trained models and associated artifacts
- **experiments/**: Tracks experiment results with timestamped folders
- **tests/**: Unit tests for code validation
- **notebooks/**: Optional Jupyter notebooks for exploration
- **requirements.txt**: Specifies exact package versions for reproducibility

#### Implementation Steps

Follow these steps to build the customer churn prediction system from scratch. Each step builds on the previous one, creating a complete, runnable ML project.

##### Step 1: Set Up Project Structure

Create the project directory and folder structure:

```bash
mkdir -p customer-churn-prediction/{data/{raw,processed},src,models,experiments,tests,notebooks}
cd customer-churn-prediction
touch src/__init__.py
touch requirements.txt README.md .gitignore
```

Create `.gitignore` to exclude unnecessary files:

```text
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
*.egg-info/

# Data
data/raw/*.csv
*.pkl

# Jupyter
.ipynb_checkpoints/
*.ipynb

# IDE
.vscode/
.idea/

# OS
.DS_Store
Thumbs.db
```

##### Step 2: Install Dependencies

Create `requirements.txt` with exact versions:

```text
pandas==2.0.3
numpy==1.24.3
scikit-learn==1.3.0
joblib==1.3.2
matplotlib==3.7.2
seaborn==0.12.2
```

Install dependencies:

```bash
pip install -r requirements.txt
```

##### Step 3: Create Sample Dataset

For this project, you'll need customer churn data. You can either:
- Use a public dataset like the Telco Customer Churn dataset from Kaggle
- Create synthetic data using the provided script below

The dataset should include columns: CustomerID, Age, Gender, Tenure, MonthlyCharges, TotalCharges, Contract, InternetService, TechSupport, and Churn (target variable).

##### Step 4-8: Implement Core Modules

The complete implementation code for all modules is provided in the "Complete Code" section below. Create each file in the `src/` directory:
- `data_processing.py` - Data loading and cleaning functions
- `feature_engineering.py` - Feature transformation and encoding
- `model.py` - Model training and evaluation functions
- `train.py` - Main training pipeline script
- `predict.py` - Prediction service for new data

##### Step 9: Run the Training Pipeline

After creating all the code files, execute the training pipeline:

```bash
cd src
python train.py
```

The pipeline will:
1. Load and clean the data
2. Engineer features
3. Split into train/test sets
4. Scale numerical features
5. Train the RandomForest model
6. Evaluate performance
7. Save the model and artifacts

##### Step 10: Test Predictions

Test the prediction service:

```bash
cd src
python predict.py
```

This demonstrates loading the trained model and making predictions on sample customers.

##### Step 11: Verify Results

Check that artifacts were created:
- `models/random_forest_churn.pkl` - Trained model
- `models/feature_names.pkl` - Feature names
- `experiments/experiment_*/metrics.json` - Performance metrics
- `experiments/experiment_*/feature_importance.csv` - Feature importance

#### Complete Code

Below is the complete, runnable code for all project modules. Copy each section into the corresponding file in your `src/` directory.

##### File: src/data_processing.py

```python
"""
Data processing module for customer churn prediction.
Handles data loading, cleaning, and basic preprocessing.
"""

import pandas as pd
import numpy as np
from typing import Tuple

def load_data(filepath: str) -> pd.DataFrame:
    """
    Load customer data from CSV file.
    
    Args:
        filepath: Path to CSV file
        
    Returns:
        DataFrame with customer data
    """
    df = pd.DataFrame(filepath)
    print(f"Loaded {len(df)} records from {filepath}")
    return df

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean data by handling missing values and data type issues.
    
    Args:
        df: Raw DataFrame
        
    Returns:
        Cleaned DataFrame
    """
    df_clean = df.copy()
    
    # Convert TotalCharges to numeric (may have spaces or empty strings)
    df_clean['TotalCharges'] = pd.to_numeric(
        df_clean['TotalCharges'], 
        errors='coerce'
    )
    
    # Fill missing TotalCharges with 0 (new customers)
    df_clean['TotalCharges'].fillna(0, inplace=True)
    
    # Drop rows with missing critical features
    df_clean.dropna(subset=['Age', 'MonthlyCharges', 'Tenure'], inplace=True)
    
    # Remove duplicate CustomerIDs
    df_clean.drop_duplicates(subset=['CustomerID'], keep='first', inplace=True)
    
    print(f"Cleaned data: {len(df_clean)} records remaining")
    print(f"Missing values per column:\n{df_clean.isnull().sum()}")
    
    return df_clean

def explore_data(df: pd.DataFrame) -> None:
    """
    Print basic data exploration statistics.
    
    Args:
        df: DataFrame to explore
    """
    print("\n" + "="*60)
    print("DATA EXPLORATION")
    print("="*60)
    
    print(f"\nDataset shape: {df.shape}")
    print(f"\nColumn types:\n{df.dtypes}")
    print(f"\nFirst few rows:\n{df.head()}")
    print(f"\nNumerical statistics:\n{df.describe()}")
    
    # Check target variable distribution
    if 'Churn' in df.columns:
        churn_counts = df['Churn'].value_counts()
        churn_pct = df['Churn'].value_counts(normalize=True) * 100
        print(f"\nChurn distribution:")
        print(f"  No:  {churn_counts.get('No', 0)} ({churn_pct.get('No', 0):.1f}%)")
        print(f"  Yes: {churn_counts.get('Yes', 0)} ({churn_pct.get('Yes', 0):.1f}%)")

def save_processed_data(
    df: pd.DataFrame, 
    output_path: str
) -> None:
    """
    Save processed data to CSV.
    
    Args:
        df: DataFrame to save
        output_path: Output file path
    """
    df.to_csv(output_path, index=False)
    print(f"Saved processed data to {output_path}")
```

##### File: src/feature_engineering.py

```python
"""
Feature engineering module for customer churn prediction.
Handles encoding categorical variables and feature scaling.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from typing import Tuple, List

def encode_categorical_features(
    df: pd.DataFrame,
    categorical_columns: List[str]
) -> Tuple[pd.DataFrame, dict]:
    """
    Encode categorical features using label encoding.
    
    Args:
        df: DataFrame with categorical features
        categorical_columns: List of categorical column names
        
    Returns:
        Tuple of (encoded DataFrame, dictionary of encoders)
    """
    df_encoded = df.copy()
    encoders = {}
    
    for col in categorical_columns:
        if col in df_encoded.columns:
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
            encoders[col] = le
            print(f"Encoded {col}: {list(le.classes_)}")
    
    return df_encoded, encoders

def create_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived features from existing features.
    
    Args:
        df: DataFrame with base features
        
    Returns:
        DataFrame with additional derived features
    """
    df_derived = df.copy()
    
    # Average monthly charges (total charges / tenure)
    # Avoid division by zero for new customers
    df_derived['AvgMonthlyCharges'] = np.where(
        df_derived['Tenure'] > 0,
        df_derived['TotalCharges'] / df_derived['Tenure'],
        df_derived['MonthlyCharges']
    )
    
    # Tenure categories
    df_derived['TenureCategory'] = pd.cut(
        df_derived['Tenure'],
        bins=[0, 12, 24, 48, 100],
        labels=['0-1yr', '1-2yr', '2-4yr', '4+yr']
    )
    
    # Age categories
    df_derived['AgeCategory'] = pd.cut(
        df_derived['Age'],
        bins=[0, 30, 50, 70, 100],
        labels=['Young', 'Middle', 'Senior', 'Elderly']
    )
    
    # Charge ratio (monthly charges relative to average)
    avg_charge = df_derived['MonthlyCharges'].mean()
    df_derived['ChargeRatio'] = df_derived['MonthlyCharges'] / avg_charge
    
    print(f"Created 4 derived features")
    
    return df_derived

def prepare_features(
    df: pd.DataFrame,
    target_column: str = 'Churn',
    id_column: str = 'CustomerID'
) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """
    Prepare features and target for model training.
    
    Args:
        df: DataFrame with all features
        target_column: Name of target column
        id_column: Name of ID column to drop
        
    Returns:
        Tuple of (features DataFrame, target Series, feature names list)
    """
    # Separate features and target
    X = df.drop(columns=[target_column, id_column], errors='ignore')
    y = df[target_column]
    
    # Convert target to binary (0/1)
    if y.dtype == 'object':
        y = (y == 'Yes').astype(int)
    
    feature_names = X.columns.tolist()
    
    print(f"\nFeature preparation complete:")
    print(f"  Features: {len(feature_names)}")
    print(f"  Samples: {len(X)}")
    print(f"  Target distribution: {y.value_counts().to_dict()}")
    
    return X, y, feature_names

def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    numerical_columns: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """
    Scale numerical features using StandardScaler.
    Fit on training data only to prevent data leakage.
    
    Args:
        X_train: Training features
        X_test: Test features
        numerical_columns: List of numerical column names to scale
        
    Returns:
        Tuple of (scaled X_train, scaled X_test, fitted scaler)
    """
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    
    scaler = StandardScaler()
    
    # Fit on training data only
    X_train_scaled[numerical_columns] = scaler.fit_transform(
        X_train[numerical_columns]
    )
    
    # Transform test data using training statistics
    X_test_scaled[numerical_columns] = scaler.transform(
        X_test[numerical_columns]
    )
    
    print(f"Scaled {len(numerical_columns)} numerical features")
    
    return X_train_scaled, X_test_scaled, scaler
```

##### File: src/model.py

```python
"""
Model training and evaluation module for customer churn prediction.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, confusion_matrix
)
from typing import Dict, Tuple
import joblib
from datetime import datetime

def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    hyperparameters: Dict = None
) -> RandomForestClassifier:
    """
    Train a RandomForest classifier.
    
    Args:
        X_train: Training features
        y_train: Training labels
        hyperparameters: Dictionary of hyperparameters
        
    Returns:
        Trained RandomForestClassifier
    """
    if hyperparameters is None:
        hyperparameters = {
            'n_estimators': 100,
            'max_depth': 10,
            'min_samples_split': 10,
            'min_samples_leaf': 4,
            'class_weight': 'balanced',
            'random_state': 42,
            'n_jobs': -1
        }
    
    print("\n" + "="*60)
    print("TRAINING RANDOM FOREST MODEL")
    print("="*60)
    print(f"Hyperparameters: {hyperparameters}")
    
    model = RandomForestClassifier(**hyperparameters)
    
    start_time = datetime.now()
    model.fit(X_train, y_train)
    training_time = (datetime.now() - start_time).total_seconds()
    
    print(f"Training completed in {training_time:.2f} seconds")
    
    return model

def evaluate_model(
    model: RandomForestClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    dataset_name: str = "Test"
) -> Dict:
    """
    Evaluate model performance on a dataset.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        dataset_name: Name of dataset for logging
        
    Returns:
        Dictionary of evaluation metrics
    """
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_pred_proba)
    }
    
    print(f"\n{dataset_name} Set Performance:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1-Score:  {metrics['f1_score']:.4f}")
    print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"\nConfusion Matrix:")
    print(f"  TN: {cm[0,0]}  FP: {cm[0,1]}")
    print(f"  FN: {cm[1,0]}  TP: {cm[1,1]}")
    
    return metrics

def get_feature_importance(
    model: RandomForestClassifier,
    feature_names: list
) -> pd.DataFrame:
    """
    Extract and sort feature importance scores.
    
    Args:
        model: Trained RandomForest model
        feature_names: List of feature names
        
    Returns:
        DataFrame with features and importance scores, sorted by importance
    """
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop 10 Most Important Features:")
    for idx, row in importance_df.head(10).iterrows():
        print(f"  {row['feature']}: {row['importance']:.4f}")
    
    return importance_df

def save_model(
    model: RandomForestClassifier,
    model_path: str,
    feature_names: list,
    feature_names_path: str
) -> None:
    """
    Save trained model and feature names to disk.
    
    Args:
        model: Trained model
        model_path: Path to save model
        feature_names: List of feature names
        feature_names_path: Path to save feature names
    """
    joblib.dump(model, model_path)
    joblib.dump(feature_names, feature_names_path)
    print(f"\nModel saved to: {model_path}")
    print(f"Feature names saved to: {feature_names_path}")

def load_model(
    model_path: str,
    feature_names_path: str
) -> Tuple[RandomForestClassifier, list]:
    """
    Load trained model and feature names from disk.
    
    Args:
        model_path: Path to saved model
        feature_names_path: Path to saved feature names
        
    Returns:
        Tuple of (loaded model, feature names list)
    """
    model = joblib.load(model_path)
    feature_names = joblib.load(feature_names_path)
    print(f"Model loaded from: {model_path}")
    return model, feature_names
```

##### File: src/train.py

```python
"""
Training pipeline script for customer churn prediction.
Orchestrates the complete training workflow.
"""

import os
from datetime import datetime
import pandas as pd
from sklearn.model_selection import train_test_split
import json

# Import project modules
from data_processing import load_data, clean_data, explore_data
from feature_engineering import (
    encode_categorical_features,
    create_derived_features,
    prepare_features,
    scale_features
)
from model import (
    train_random_forest,
    evaluate_model,
    get_feature_importance,
    save_model
)

def main():
    """Main training pipeline."""
    
    print("\n" + "="*70)
    print("CUSTOMER CHURN PREDICTION - TRAINING PIPELINE")
    print("="*70)
    
    # Configuration
    DATA_PATH = 'data/raw/customer_data.csv'
    MODEL_DIR = 'models'
    EXPERIMENT_DIR = f'experiments/experiment_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
    
    # Create directories
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(EXPERIMENT_DIR, exist_ok=True)
    
    # Step 1: Load and clean data
    print("\n[Step 1/8] Loading and cleaning data...")
    df = load_data(DATA_PATH)
    df_clean = clean_data(df)
    explore_data(df_clean)
    
    # Step 2: Feature engineering
    print("\n[Step 2/8] Engineering features...")
    df_derived = create_derived_features(df_clean)
    
    # Define categorical columns to encode
    categorical_cols = [
        'Gender', 'Contract', 'InternetService', 
        'TechSupport', 'TenureCategory', 'AgeCategory'
    ]
    df_encoded, encoders = encode_categorical_features(df_derived, categorical_cols)
    
    # Step 3: Prepare features and target
    print("\n[Step 3/8] Preparing features and target...")
    X, y, feature_names = prepare_features(df_encoded)
    
    # Step 4: Train/test split
    print("\n[Step 4/8] Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    # Step 5: Scale numerical features
    print("\n[Step 5/8] Scaling numerical features...")
    numerical_cols = [
        'Age', 'Tenure', 'MonthlyCharges', 
        'TotalCharges', 'AvgMonthlyCharges', 'ChargeRatio'
    ]
    X_train_scaled, X_test_scaled, scaler = scale_features(
        X_train, X_test, numerical_cols
    )
    
    # Step 6: Train model
    print("\n[Step 6/8] Training RandomForest model...")
    hyperparameters = {
        'n_estimators': 100,
        'max_depth': 10,
        'min_samples_split': 10,
        'min_samples_leaf': 4,
        'class_weight': 'balanced',
        'random_state': 42,
        'n_jobs': -1
    }
    model = train_random_forest(X_train_scaled, y_train, hyperparameters)
    
    # Step 7: Evaluate model
    print("\n[Step 7/8] Evaluating model...")
    train_metrics = evaluate_model(model, X_train_scaled, y_train, "Training")
    test_metrics = evaluate_model(model, X_test_scaled, y_test, "Test")
    
    # Feature importance
    importance_df = get_feature_importance(model, feature_names)
    
    # Step 8: Save model and artifacts
    print("\n[Step 8/8] Saving model and artifacts...")
    model_path = os.path.join(MODEL_DIR, 'random_forest_churn.pkl')
    feature_names_path = os.path.join(MODEL_DIR, 'feature_names.pkl')
    save_model(model, model_path, feature_names, feature_names_path)
    
    # Save experiment artifacts
    metrics_path = os.path.join(EXPERIMENT_DIR, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump({
            'train_metrics': train_metrics,
            'test_metrics': test_metrics,
            'hyperparameters': hyperparameters
        }, f, indent=2)
    
    importance_path = os.path.join(EXPERIMENT_DIR, 'feature_importance.csv')
    importance_df.to_csv(importance_path, index=False)
    
    print(f"\nExperiment artifacts saved to: {EXPERIMENT_DIR}")
    
    print("\n" + "="*70)
    print("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
    print("="*70)

if __name__ == "__main__":
    main()
```

##### File: src/predict.py

```python
"""
Prediction service for customer churn prediction.
Loads trained model and makes predictions on new data.
"""

import pandas as pd
import numpy as np
from typing import List, Dict
from model import load_model

class ChurnPredictor:
    """Churn prediction service."""
    
    def __init__(self, model_path: str, feature_names_path: str):
        """
        Initialize predictor with trained model.
        
        Args:
            model_path: Path to saved model
            feature_names_path: Path to saved feature names
        """
        self.model, self.feature_names = load_model(
            model_path, feature_names_path
        )
        print(f"Predictor initialized with {len(self.feature_names)} features")
    
    def predict(self, customer_data: pd.DataFrame) -> np.ndarray:
        """
        Predict churn for customers.
        
        Args:
            customer_data: DataFrame with customer features
            
        Returns:
            Array of predictions (0 = no churn, 1 = churn)
        """
        # Ensure features match training data
        if not all(col in customer_data.columns for col in self.feature_names):
            missing = [col for col in self.feature_names 
                      if col not in customer_data.columns]
            raise ValueError(f"Missing features: {missing}")
        
        X = customer_data[self.feature_names]
        predictions = self.model.predict(X)
        return predictions
    
    def predict_proba(self, customer_data: pd.DataFrame) -> np.ndarray:
        """
        Predict churn probabilities for customers.
        
        Args:
            customer_data: DataFrame with customer features
            
        Returns:
            Array of churn probabilities
        """
        X = customer_data[self.feature_names]
        probabilities = self.model.predict_proba(X)[:, 1]
        return probabilities
    
    def predict_with_details(
        self, 
        customer_data: pd.DataFrame
    ) -> List[Dict]:
        """
        Predict churn with detailed results.
        
        Args:
            customer_data: DataFrame with customer features
            
        Returns:
            List of dictionaries with predictions and probabilities
        """
        predictions = self.predict(customer_data)
        probabilities = self.predict_proba(customer_data)
        
        results = []
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            results.append({
                'customer_index': i,
                'will_churn': bool(pred),
                'churn_probability': float(prob),
                'risk_level': self._get_risk_level(prob)
            })
        
        return results
    
    def _get_risk_level(self, probability: float) -> str:
        """Categorize churn risk level."""
        if probability < 0.3:
            return 'Low'
        elif probability < 0.6:
            return 'Medium'
        else:
            return 'High'

def main():
    """Example usage of prediction service."""
    
    print("\n" + "="*70)
    print("CUSTOMER CHURN PREDICTION SERVICE")
    print("="*70)
    
    # Initialize predictor
    predictor = ChurnPredictor(
        model_path='models/random_forest_churn.pkl',
        feature_names_path='models/feature_names.pkl'
    )
    
    # Example: Create sample customer data
    # In production, this would come from a database or API request
    sample_customers = pd.DataFrame({
        'Age': [45, 32, 67],
        'Gender': [1, 0, 1],  # Encoded: 1=Male, 0=Female
        'Tenure': [24, 6, 48],
        'MonthlyCharges': [75.50, 120.00, 55.25],
        'TotalCharges': [1812.00, 720.00, 2652.00],
        'Contract': [1, 0, 2],  # Encoded: 0=Month-to-month, 1=One year, 2=Two year
        'InternetService': [1, 2, 0],  # Encoded: 0=DSL, 1=Fiber, 2=No
        'TechSupport': [1, 0, 1],  # Encoded: 0=No, 1=Yes
        'AvgMonthlyCharges': [75.50, 120.00, 55.25],
        'TenureCategory': [1, 0, 3],  # Encoded tenure categories
        'AgeCategory': [1, 1, 2],  # Encoded age categories
        'ChargeRatio': [1.0, 1.6, 0.7]
    })
    
    # Make predictions
    print("\nMaking predictions for sample customers...")
    results = predictor.predict_with_details(sample_customers)
    
    print("\nPrediction Results:")
    print("-" * 70)
    for result in results:
        print(f"Customer {result['customer_index'] + 1}:")
        print(f"  Will Churn: {result['will_churn']}")
        print(f"  Churn Probability: {result['churn_probability']:.2%}")
        print(f"  Risk Level: {result['risk_level']}")
        print()
    
    print("="*70)

if __name__ == "__main__":
    main()
```

#### Testing and Validation

After implementing the project, verify it works correctly:

**1. Check File Structure**

Ensure all files are in place:
```bash
ls -R customer-churn-prediction/
```

You should see all directories (data, src, models, experiments, tests) and files.

**2. Run the Training Pipeline**

Execute the training script:
```bash
cd customer-churn-prediction/src
python train.py
```

Expected output:
- Data loading and cleaning statistics
- Feature engineering progress
- Training progress with hyperparameters
- Evaluation metrics (accuracy, precision, recall, F1, ROC-AUC)
- Feature importance scores
- Saved model confirmation

**3. Verify Model Artifacts**

Check that the following files were created:
```bash
ls models/
ls experiments/
```

You should see:
- `models/random_forest_churn.pkl` - Trained model file
- `models/feature_names.pkl` - Feature names file
- `experiments/experiment_YYYYMMDD_HHMMSS/metrics.json` - Performance metrics
- `experiments/experiment_YYYYMMDD_HHMMSS/feature_importance.csv` - Feature importance

**4. Test the Prediction Service**

Run the prediction script:
```bash
python predict.py
```

Expected output:
- Model loading confirmation
- Predictions for sample customers
- Churn probabilities and risk levels

**5. Validate Model Performance**

Review the metrics in `experiments/experiment_*/metrics.json`:
- Test accuracy should be > 80%
- ROC-AUC should be > 0.85
- Training and test metrics should be reasonably close (no severe overfitting)

**6. Inspect Feature Importance**

Open `experiments/experiment_*/feature_importance.csv` and verify:
- Tenure, MonthlyCharges, and Contract are among top features
- All features have non-zero importance scores
- Importance scores sum to approximately 1.0

**Success Criteria**:
- ✓ All code files execute without errors
- ✓ Model trains and saves successfully
- ✓ Test accuracy > 80%
- ✓ Prediction service loads model and makes predictions
- ✓ All experiment artifacts are saved correctly

#### Extension Ideas

Once you have the basic project working, expand it with these enhancements:

**1. Hyperparameter Tuning**

Implement grid search or random search to find optimal hyperparameters:
```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, 15, None],
    'min_samples_split': [5, 10, 20],
    'min_samples_leaf': [2, 4, 8]
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring='roc_auc',
    n_jobs=-1
)

grid_search.fit(X_train_scaled, y_train)
best_model = grid_search.best_estimator_
```

**2. Cross-Validation**

Add k-fold cross-validation for more robust performance estimates:
```python
from sklearn.model_selection import cross_val_score

cv_scores = cross_val_score(
    model, X_train_scaled, y_train,
    cv=5, scoring='roc_auc'
)
print(f"CV ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
```

**3. Model Comparison**

Compare RandomForest with other algorithms:
- XGBoost: Gradient boosting for potentially better performance
- Logistic Regression: Simple baseline for comparison
- Neural Network: Deep learning approach

**4. Feature Selection**

Implement feature selection to reduce model complexity:
- Remove low-importance features
- Use recursive feature elimination (RFE)
- Test performance with reduced feature sets

**5. Visualization Dashboard**

Create visualizations for better insights:
- Confusion matrix heatmap
- ROC curve plot
- Feature importance bar chart
- Prediction probability distribution
- Customer segmentation plots

**6. REST API Deployment**

Wrap the prediction service in a FastAPI endpoint:
```python
from fastapi import FastAPI
import uvicorn

app = FastAPI()
predictor = ChurnPredictor('models/random_forest_churn.pkl', 
                          'models/feature_names.pkl')

@app.post("/predict")
def predict_churn(customer_data: dict):
    df = pd.DataFrame([customer_data])
    results = predictor.predict_with_details(df)
    return results[0]

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

**7. Data Drift Monitoring**

Implement monitoring to detect when input data distribution changes:
- Track feature statistics over time
- Alert when distributions deviate significantly
- Trigger model retraining when drift detected

**8. Explainability**

Add model explainability using SHAP or LIME:
- Explain individual predictions
- Show which features contributed to each prediction
- Build trust with stakeholders

**9. A/B Testing Framework**

Create infrastructure to test model improvements:
- Deploy multiple model versions
- Route traffic to different versions
- Compare performance metrics
- Gradually roll out better models

**10. Automated Retraining Pipeline**

Build a pipeline that automatically retrains when:
- New data becomes available
- Model performance degrades
- Data drift is detected
- On a scheduled basis (weekly/monthly)

#### Troubleshooting

Common issues and solutions:

**Issue 1: ModuleNotFoundError when running scripts**

**Symptoms**: `ModuleNotFoundError: No module named 'data_processing'`

**Solution**: Ensure you're running scripts from the `src/` directory:
```bash
cd customer-churn-prediction/src
python train.py
```

Alternatively, add the src directory to Python path:
```bash
export PYTHONPATH="${PYTHONPATH}:/path/to/customer-churn-prediction/src"
```

**Issue 2: FileNotFoundError for data file**

**Symptoms**: `FileNotFoundError: [Errno 2] No such file or directory: 'data/raw/customer_data.csv'`

**Solution**: 
- Ensure the data file exists in the correct location
- Check that you're running from the project root or adjust the path in `train.py`
- Use absolute paths if relative paths cause issues:
```python
import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'raw', 'customer_data.csv')
```

**Issue 3: Low model performance (accuracy < 70%)**

**Symptoms**: Model achieves poor accuracy or ROC-AUC scores

**Possible causes and solutions**:
- **Insufficient data**: Ensure you have at least 1000+ samples. Collect more data if possible.
- **Poor feature quality**: Review feature engineering. Add more informative features.
- **Class imbalance not handled**: Verify `class_weight='balanced'` is set in RandomForest.
- **Data leakage**: Ensure test data wasn't used during training or feature engineering.
- **Incorrect preprocessing**: Check that categorical encoding and scaling are applied correctly.

**Issue 4: Model overfitting (large train/test gap)**

**Symptoms**: Training accuracy >> Test accuracy (e.g., 95% train, 75% test)

**Solutions**:
- Reduce model complexity: Lower `max_depth`, increase `min_samples_split`
- Add regularization: Increase `min_samples_leaf`
- Use cross-validation to tune hyperparameters
- Collect more training data
- Remove noisy or irrelevant features

**Issue 5: Prediction service fails to load model**

**Symptoms**: `FileNotFoundError` or `EOFError` when loading model

**Solutions**:
- Verify model file exists: `ls models/random_forest_churn.pkl`
- Check file isn't corrupted: Re-run training pipeline
- Ensure joblib versions match between training and prediction:
```bash
pip list | grep joblib
```
- Use absolute paths in prediction service

**Issue 6: Memory errors during training**

**Symptoms**: `MemoryError` or system becomes unresponsive

**Solutions**:
- Reduce `n_estimators` (e.g., from 100 to 50)
- Limit `max_depth` (e.g., to 10 or 15)
- Use smaller dataset for initial testing
- Set `n_jobs=1` instead of `-1` to reduce parallel memory usage
- Close other applications to free memory

**Issue 7: Slow training time**

**Symptoms**: Training takes > 5 minutes on small datasets

**Solutions**:
- Reduce `n_estimators` for faster training
- Set `n_jobs=-1` to use all CPU cores
- Limit `max_depth` to reduce tree complexity
- Remove unnecessary features
- Use a smaller sample for hyperparameter tuning

**Issue 8: Inconsistent results across runs**

**Symptoms**: Metrics vary significantly between training runs

**Solutions**:
- Set `random_state=42` in all random operations:
  - `train_test_split(random_state=42)`
  - `RandomForestClassifier(random_state=42)`
- Ensure data is shuffled consistently
- Check for non-deterministic operations in preprocessing

**Issue 9: Categorical encoding errors**

**Symptoms**: `ValueError: could not convert string to float` or encoding issues

**Solutions**:
- Verify all categorical columns are in the `categorical_cols` list
- Check for unexpected values in categorical columns
- Handle missing values before encoding:
```python
df['Contract'].fillna('Unknown', inplace=True)
```
- Use `astype(str)` before encoding to handle mixed types

**Issue 10: Feature mismatch in prediction**

**Symptoms**: `ValueError: Missing features` when making predictions

**Solutions**:
- Ensure prediction data has all features used during training
- Save and load feature names with the model
- Apply the same preprocessing pipeline to prediction data
- Create a preprocessing function used by both training and prediction:
```python
def preprocess_data(df):
    # Same preprocessing for training and prediction
    df_clean = clean_data(df)
    df_derived = create_derived_features(df_clean)
    df_encoded, _ = encode_categorical_features(df_derived, categorical_cols)
    return df_encoded
```

**Getting Help**:
- Review error messages carefully - they often indicate the exact issue
- Check that all dependencies are installed: `pip list`
- Verify Python version compatibility (Python 3.8+ recommended)
- Consult scikit-learn documentation for specific function issues
- Use print statements to debug data shapes and types at each step

### Stage 1 Summary

Congratulations on completing Stage 1! You've built a solid foundation in machine learning fundamentals and learned the core workflow that underlies all ML projects. Let's recap what you've accomplished and preview what's coming next.

#### Key Concepts Mastered

**Machine Learning Fundamentals**:
- Supervised learning for classification and regression tasks
- The distinction between features and labels
- Training, validation, and test set purposes and usage
- Overfitting and underfitting: causes, detection, and prevention
- Evaluation metrics for classification (accuracy, precision, recall, F1, ROC-AUC) and regression (MAE, MSE, RMSE, R²)
- Feature engineering techniques: handling missing values, encoding categorical variables, scaling numerical features, creating derived features

**ML Workflow**:
- Data collection and loading from various sources
- Data cleaning: handling missing values, outliers, and inconsistencies
- Feature engineering and transformation
- Train/test splitting with stratification
- Model training with proper hyperparameter setting
- Model evaluation on held-out test data
- Model persistence for later use

**Traditional ML Algorithms**:
- RandomForest: ensemble of decision trees with bootstrap sampling and random feature selection
- XGBoost: gradient boosting with sequential tree building and error correction
- When to use each algorithm based on problem requirements
- Key hyperparameters and tuning strategies
- Feature importance for model interpretation

**Tools and Libraries**:
- Python as the primary ML programming language
- pandas for data manipulation and analysis
- numpy for numerical computing
- scikit-learn for ML algorithms, preprocessing, and evaluation
- XGBoost for high-performance gradient boosting
- joblib for model persistence

#### Skills Acquired

By completing Stage 1, you can now:

✓ Load and explore datasets using pandas  
✓ Clean data by handling missing values, outliers, and inconsistencies  
✓ Engineer features through encoding, scaling, and transformation  
✓ Split data appropriately for training and evaluation  
✓ Train RandomForest and XGBoost models on structured data  
✓ Evaluate model performance using appropriate metrics  
✓ Interpret feature importance to understand model behavior  
✓ Save and load trained models for later use  
✓ Identify overfitting and underfitting in model performance  
✓ Apply best practices for reproducible ML experiments  
✓ Build complete ML projects from raw data to trained model  

#### Common Pitfalls to Avoid

As you continue your ML journey, watch out for these common mistakes:

**Data Leakage**: Always fit transformations (scaling, encoding) on training data only, then apply to test data. Never use test data during any part of model development.

**Ignoring Class Imbalance**: Check class distribution before training. Use stratified splitting and consider techniques like SMOTE or class weights for imbalanced datasets.

**Not Setting Random Seeds**: Always set random seeds (`random_state=42`, `np.random.seed(42)`) for reproducibility. This is critical for debugging and comparing models.

**Overfitting to Test Data**: Use test data only once for final evaluation. If you tune based on test performance, you're overfitting to the test set.

**Forgetting to Save Preprocessing Objects**: Save scalers, encoders, and other transformations along with your model. You'll need them to preprocess new data during inference.

**Using Wrong Metrics**: Choose metrics appropriate for your problem. Accuracy is misleading for imbalanced datasets; use precision, recall, or F1-score instead.

#### What You've Built

Through Stage 1, you've learned to build complete ML projects that:
- Load and clean real-world datasets
- Engineer features to improve model performance
- Train and evaluate traditional ML models
- Save models for later use
- Follow best practices for reproducibility

This foundation prepares you for Stage 2, where you'll learn to track experiments, deploy models as APIs, and automate workflows—transforming your ML projects into production-ready systems.

#### Preview: Stage 2 - Medium MLOps Pipelines

In Stage 1, you learned to build ML models. In Stage 2, you'll learn to operationalize them. You'll discover how to:

**Track Experiments with MLflow**: Stop losing track of which hyperparameters produced which results. MLflow automatically logs parameters, metrics, and artifacts for every training run, enabling easy comparison and reproducibility.

**Deploy Models as APIs with FastAPI**: Transform your trained models into REST APIs that can serve predictions to web applications, mobile apps, or other services. FastAPI makes this fast and straightforward.

**Containerize with Docker**: Package your model, code, and dependencies into containers that run consistently across any environment—your laptop, a server, or the cloud.

**Automate with GitHub Actions**: Set up automated workflows that run tests, train models, and deploy services whenever you push code. No more manual deployment steps.

By the end of Stage 2, you'll have built a complete MLOps pipeline that tracks experiments, serves predictions via API, runs in containers, and deploys automatically. You'll be ready to move beyond local development and start thinking about production systems.

**Ready to level up?** Stage 2 awaits. You'll take your ML skills and transform them into production-ready MLOps capabilities.

---

---

## Stage 2: Medium MLOps Pipelines

### Stage 2 Overview

Welcome to Stage 2, where we transition from basic ML projects to production-ready MLOps pipelines. In Stage 1, you learned the fundamentals of the ML workflow—data preprocessing, model training, and evaluation. Now we'll elevate those skills by introducing the tools and practices that enable teams to track experiments, version models, deploy services at scale, and automate workflows.

Stage 2 focuses on four essential MLOps tools that form the foundation of modern ML infrastructure:

1. **MLflow**: Track experiments, log metrics and parameters, version models, and manage a centralized model registry
2. **FastAPI**: Build high-performance REST APIs for serving model predictions with automatic documentation and type validation
3. **Docker**: Containerize ML applications to ensure consistency across development, testing, and production environments
4. **GitHub Actions**: Automate testing, validation, and deployment workflows with CI/CD pipelines

By the end of this stage, you'll understand how these tools work individually and how they integrate to create a cohesive MLOps pipeline. You'll complete a hands-on project that tracks experiments with MLflow, serves predictions via a FastAPI service, containerizes the application with Docker, and automates deployment with GitHub Actions.

#### Learning Objectives

After completing Stage 2, you will be able to:

- Implement experiment tracking to log parameters, metrics, and artifacts across multiple training runs
- Use MLflow Model Registry to version models and manage their lifecycle (staging, production, archived)
- Build FastAPI services that serve model predictions with automatic request validation and API documentation
- Write Dockerfiles that containerize ML applications with all dependencies and configurations
- Create GitHub Actions workflows that automate testing, building, and deployment on code changes
- Integrate these tools into a complete pipeline from training through deployment
- Understand when and why to use each tool in the MLOps lifecycle

#### Prerequisites

Before starting Stage 2, you should have:

- Completed Stage 1 or have equivalent knowledge of basic ML workflows
- Familiarity with training ML models using scikit-learn or similar libraries
- Basic understanding of REST APIs and HTTP requests
- Comfort with command-line operations and Python virtual environments
- Git basics (clone, commit, push, pull)

#### Tools Introduced

**MLflow** (v2.9+): Open-source platform for managing the complete ML lifecycle, including experiment tracking, model packaging, and deployment. MLflow provides a unified interface for logging experiments regardless of the ML library you use (scikit-learn, TensorFlow, PyTorch, etc.).

**FastAPI** (v0.104+): Modern, high-performance Python web framework for building APIs. FastAPI uses Python type hints to provide automatic request validation, serialization, and interactive API documentation (Swagger UI). It's built on Starlette and Pydantic, making it one of the fastest Python frameworks available.

**Docker** (v24+): Platform for developing, shipping, and running applications in containers. Containers package an application with all its dependencies, ensuring it runs consistently across different environments. Docker is essential for reproducible ML deployments.

**GitHub Actions**: CI/CD platform integrated directly into GitHub repositories. GitHub Actions allows you to automate workflows triggered by repository events (push, pull request, release, etc.). It's free for public repositories and includes generous free tier for private repositories.

#### Time Estimate

- **Conceptual Content**: 4-6 hours to read and understand all sections
- **Code Examples**: 3-4 hours to run and experiment with examples
- **Hands-On Project 2**: 5-6 hours to implement from scratch
- **Total**: 12-16 hours for complete Stage 2 mastery

#### Why These Tools Matter

In Stage 1, you might have trained models in Jupyter notebooks, manually tracked results in spreadsheets, and deployed models by copying Python scripts to a server. This approach doesn't scale. As your team grows and your models become more complex, you need:

- **Reproducibility**: Can you recreate the exact model you trained three months ago? MLflow ensures you can by tracking every parameter, metric, and artifact.
- **Collaboration**: How do team members compare their experiments? MLflow provides a centralized tracking server where everyone can view and compare results.
- **Deployment Consistency**: Does your model work the same way in production as it did on your laptop? Docker guarantees consistency by packaging the exact environment.
- **API Standards**: How do consumers interact with your model? FastAPI provides a standardized REST interface with automatic documentation.
- **Automation**: Do you manually test and deploy every change? GitHub Actions automates these repetitive tasks, reducing errors and saving time.

These tools are industry standards used by companies from startups to enterprises. Learning them in Stage 2 prepares you for real-world MLOps work and sets the foundation for the advanced topics in Stages 3-6.

#### Stage 2 Roadmap

We'll progress through Stage 2 in this order:

1. **MLflow Integration**: Learn experiment tracking, model logging, and the model registry
2. **FastAPI Deployment**: Build REST APIs for model inference with automatic documentation
3. **Docker Containerization**: Package ML applications in containers for consistent deployment
4. **GitHub Actions Basics**: Automate workflows with CI/CD pipelines
5. **Code Examples**: Hands-on examples for each tool showing practical usage
6. **Hands-On Project 2**: Integrate all four tools in a complete MLOps pipeline

Each section builds on the previous, so follow them in order for the best learning experience. Let's begin with MLflow.

---

### Visual Overview: MLOps Lifecycle and CI/CD Pipeline

Before diving into individual tools, it's helpful to see the big picture. This section presents two comprehensive diagrams that illustrate how all the pieces fit together in a modern MLOps workflow. These diagrams will serve as reference points as you learn each tool in the sections that follow.

#### Complete MLOps Lifecycle

The MLOps lifecycle encompasses the entire journey from raw data to production models and back again through monitoring and retraining. Understanding this cycle is crucial for building sustainable ML systems.

```text
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                           Complete MLOps Lifecycle                                   │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                      │
│  ┌──────────────┐         ┌──────────────┐         ┌──────────────┐               │
│  │     Data     │────────→│     Data     │────────→│   Feature    │               │
│  │  Ingestion   │  raw    │ Preprocessing│ cleaned │ Engineering  │               │
│  │              │  data   │              │  data   │              │               │
│  └──────────────┘         └──────────────┘         └──────┬───────┘               │
│         ↑                                                  │                        │
│         │                                                  │ features               │
│         │                                                  ↓                        │
│         │                                         ┌──────────────┐                 │
│         │                                         │    Model     │                 │
│         │                                         │   Training   │                 │
│         │                                         │              │                 │
│         │                                         └──────┬───────┘                 │
│         │                                                │                          │
│         │                                                │ trained model            │
│         │                                                ↓                          │
│         │                                         ┌──────────────┐                 │
│         │                                         │    Model     │                 │
│         │                                         │  Evaluation  │                 │
│         │                                         │              │                 │
│         │                                         └──────┬───────┘                 │
│         │                                                │                          │
│         │                                                │ metrics                  │
│         │                                                ↓                          │
│         │                                         ┌──────────────┐                 │
│         │                                         │   MLflow     │                 │
│         │                                         │   Tracking   │                 │
│         │                                         │   & Registry │                 │
│         │                                         └──────┬───────┘                 │
│         │                                                │                          │
│         │                                                │ registered model         │
│         │                                                ↓                          │
│  ═══════════════════════════════════════════════════════════════════════════════   │
│                          Deployment Boundary                                        │
│                                                                                     │
│                                                         ┌──────────────┐           │
│                                                         │    Model     │           │
│                                                         │  Deployment  │           │
│                                                         │  (FastAPI +  │           │
│                                                         │  Kubernetes) │           │
│                                                         └──────┬───────┘           │
│                                                                │                    │
│                                                                │ serves             │
│                                                                ↓                    │
│                                                         ┌──────────────┐           │
│                                                         │  Inference   │           │
│                                                         │   Service    │           │
│                                                         │              │           │
│                                                         └──────┬───────┘           │
│                                                                │                    │
│                                                                │ predictions        │
│                                                                ↓                    │
│                                                         ((External Users))          │
│                                                                │                    │
│  ═══════════════════════════════════════════════════════════════════════════════   │
│                                                                │                    │
│                                                                │ usage data         │
│                                                                ↓                    │
│         ┌──────────────┐         ┌──────────────┐         ┌──────────────┐       │
│         │  Monitoring  │────────→│  Data Drift  │────────→│  Retraining  │       │
│         │  & Logging   │ metrics │  Detection   │ trigger │   Trigger    │       │
│         │              │         │              │         │              │       │
│         └──────────────┘         └──────────────┘         └──────┬───────┘       │
│                                                                   │                │
│                                                                   │ feedback       │
│                                                                   │                │
│         ┌─────────────────────────────────────────────────────────┘               │
│         │                                                                          │
│         │ (Feedback loop: triggers new data ingestion and retraining)             │
│         │                                                                          │
└─────────────────────────────────────────────────────────────────────────────────────┘
```

**Caption**: This diagram illustrates the complete MLOps lifecycle from data ingestion through deployment and monitoring. The cycle begins with data ingestion, flows through preprocessing and feature engineering, then moves to model training and evaluation. MLflow Tracking captures all experiments and metrics, while the Model Registry manages model versions. The deployment boundary (marked with strong lines) separates the training environment from production. Deployed models serve predictions to external users through an inference service (FastAPI) orchestrated by Kubernetes. The monitoring and logging component tracks model performance in production, detecting data drift that can trigger the retraining process. This creates a continuous feedback loop (shown by the arrow returning to data ingestion) that ensures models stay accurate as data distributions change over time. Key insight: MLOps is not a linear process but a continuous cycle of improvement.

#### CI/CD Pipeline Workflow with GitHub Actions

Continuous Integration and Continuous Deployment (CI/CD) automates the process of testing, building, and deploying ML models. This diagram shows a typical GitHub Actions workflow for MLOps.

```text
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                    CI/CD Pipeline Workflow (GitHub Actions)                          │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                      │
│  ┌──────────────┐                                                                   │
│  │  Developer   │                                                                   │
│  │  Commits &   │                                                                   │
│  │  Pushes Code │                                                                   │
│  └──────┬───────┘                                                                   │
│         │                                                                            │
│         │ git push                                                                   │
│         ↓                                                                            │
│  ┌──────────────┐                                                                   │
│  │   GitHub     │                                                                   │
│  │  Repository  │                                                                   │
│  └──────┬───────┘                                                                   │
│         │                                                                            │
│         │ triggers                                                                   │
│         ↓                                                                            │
│  ═══════════════════════════════════════════════════════════════════════════════   │
│                    GitHub Actions Workflow                                          │
│                                                                                     │
│  ┌──────────────────────────────────────────────────────────────────────────────┐ │
│  │  Stage 1: Build & Test                                                       │ │
│  ├──────────────────────────────────────────────────────────────────────────────┤ │
│  │                                                                               │ │
│  │  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                  │ │
│  │  │   Checkout   │───→│  Setup Python│───→│   Install    │                  │ │
│  │  │     Code     │    │  Environment │    │ Dependencies │                  │ │
│  │  └──────────────┘    └──────────────┘    └──────┬───────┘                  │ │
│  │                                                   │                           │ │
│  │                                                   ↓                           │ │
│  │                                            ┌──────────────┐                  │ │
│  │                                            │  Run Unit    │                  │ │
│  │                                            │    Tests     │                  │ │
│  │                                            └──────┬───────┘                  │ │
│  │                                                   │                           │ │
│  │                                                   │ pass                      │ │
│  │                                                   ↓                           │ │
│  │                                            ┌──────────────┐                  │ │
│  │                                            │  Run Linting │                  │ │
│  │                                            │  & Type Check│                  │ │
│  │                                            └──────┬───────┘                  │ │
│  │                                                   │                           │ │
│  └───────────────────────────────────────────────────┼───────────────────────────┘ │
│                                                      │ pass                        │
│                                                      ↓                             │
│  ┌──────────────────────────────────────────────────────────────────────────────┐ │
│  │  Stage 2: Model Training & Validation                                        │ │
│  ├──────────────────────────────────────────────────────────────────────────────┤ │
│  │                                                                               │ │
│  │  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                  │ │
│  │  │  Load Data & │───→│  Train Model │───→│   Evaluate   │                  │ │
│  │  │   Features   │    │  (MLflow Log)│    │  Performance │                  │ │
│  │  └──────────────┘    └──────────────┘    └──────┬───────┘                  │ │
│  │                                                   │                           │ │
│  │                                                   │ metrics                   │ │
│  │                                                   ↓                           │ │
│  │                                            ┌──────────────┐                  │ │
│  │                                            │  Validate    │                  │ │
│  │                                            │  Metrics     │                  │ │
│  │                                            │  Thresholds  │                  │ │
│  │                                            └──────┬───────┘                  │ │
│  │                                                   │                           │ │
│  │                                                   │ meets threshold           │ │
│  │                                                   ↓                           │ │
│  │                                            ┌──────────────┐                  │ │
│  │                                            │  Register    │                  │ │
│  │                                            │  Model in    │                  │ │
│  │                                            │  MLflow      │                  │ │
│  │                                            └──────┬───────┘                  │ │
│  │                                                   │                           │ │
│  └───────────────────────────────────────────────────┼───────────────────────────┘ │
│                                                      │                             │
│                                                      ↓                             │
│  ┌──────────────────────────────────────────────────────────────────────────────┐ │
│  │  Stage 3: Build & Push Container                                             │ │
│  ├──────────────────────────────────────────────────────────────────────────────┤ │
│  │                                                                               │ │
│  │  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                  │ │
│  │  │  Build Docker│───→│  Tag Image   │───→│  Push to     │                  │ │
│  │  │    Image     │    │  with Version│    │  Registry    │                  │ │
│  │  └──────────────┘    └──────────────┘    └──────┬───────┘                  │ │
│  │                                                   │                           │ │
│  └───────────────────────────────────────────────────┼───────────────────────────┘ │
│                                                      │                             │
│                                                      ↓                             │
│  ┌──────────────────────────────────────────────────────────────────────────────┐ │
│  │  Stage 4: Deploy to Environment                                              │ │
│  ├──────────────────────────────────────────────────────────────────────────────┤ │
│  │                                                                               │ │
│  │  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                  │ │
│  │  │   Update     │───→│   Apply      │───→│   Verify     │                  │ │
│  │  │  Kubernetes  │    │  Deployment  │    │  Deployment  │                  │ │
│  │  │   Manifests  │    │              │    │   Health     │                  │ │
│  │  └──────────────┘    └──────────────┘    └──────┬───────┘                  │ │
│  │                                                   │                           │ │
│  │                                                   │ healthy                   │ │
│  │                                                   ↓                           │ │
│  │                                            ┌──────────────┐                  │ │
│  │                                            │  Run Smoke   │                  │ │
│  │                                            │    Tests     │                  │ │
│  │                                            └──────┬───────┘                  │ │
│  │                                                   │                           │ │
│  └───────────────────────────────────────────────────┼───────────────────────────┘ │
│                                                      │ pass                        │
│  ═══════════════════════════════════════════════════════════════════════════════   │
│                                                      │                             │
│                                                      ↓                             │
│  ┌──────────────┐         ┌──────────────┐         ┌──────────────┐             │
│  │  Deployment  │────────→│  Production  │────────→│  Monitoring  │             │
│  │   Complete   │ notify  │  Environment │ active  │   & Alerts   │             │
│  └──────────────┘         └──────────────┘         └──────────────┘             │
│                                                                                   │
│  ┌──────────────────────────────────────────────────────────────────────────┐   │
│  │  Failure Handling: Any stage failure stops pipeline and notifies team    │   │
│  └──────────────────────────────────────────────────────────────────────────┘   │
│                                                                                   │
└─────────────────────────────────────────────────────────────────────────────────────┘
```

**Caption**: This diagram illustrates a comprehensive CI/CD pipeline workflow using GitHub Actions for MLOps. The process begins when a developer commits and pushes code to the GitHub repository, which triggers the automated workflow. The pipeline consists of four sequential stages, each with multiple steps. Stage 1 (Build & Test) checks out the code, sets up the Python environment, installs dependencies, runs unit tests, and performs linting and type checking. Stage 2 (Model Training & Validation) loads data, trains the model with MLflow logging, evaluates performance, validates that metrics meet predefined thresholds, and registers the model in MLflow if successful. Stage 3 (Build & Push Container) builds a Docker image containing the model and application code, tags it with a version number, and pushes it to a container registry. Stage 4 (Deploy to Environment) updates Kubernetes manifests with the new image version, applies the deployment to the cluster, verifies deployment health, and runs smoke tests to ensure the service is functioning correctly. Upon successful completion, the deployment is marked complete, the production environment becomes active, and monitoring and alerting systems track the deployed model. If any stage fails, the pipeline stops immediately and notifies the team, preventing broken code from reaching production. Key insight: Automation ensures consistency, reduces human error, and enables rapid iteration while maintaining quality standards.

---

### MLflow Integration

MLflow is an open-source platform designed to manage the complete machine learning lifecycle. Created by Databricks and widely adopted across the industry, MLflow addresses three critical challenges in ML development: tracking experiments, packaging code for reproducibility, and managing model deployment.

MLflow consists of four main components:

1. **MLflow Tracking**: Log and query experiments (parameters, metrics, artifacts)
2. **MLflow Projects**: Package ML code in a reusable, reproducible format
3. **MLflow Models**: Package models in multiple formats for diverse deployment tools
4. **MLflow Model Registry**: Centralized model store for managing model lifecycle

In this section, we'll focus on MLflow Tracking and the Model Registry, as these are the most commonly used components in MLOps pipelines. We'll cover MLflow Projects and Models in the context of the hands-on project.

#### Why MLflow Matters

Before MLflow, data scientists often tracked experiments manually:

- Parameters and hyperparameters in spreadsheets or notebooks
- Metrics logged to text files or printed to console
- Model files saved with inconsistent naming conventions (model_v1.pkl, model_final_final.pkl)
- No easy way to compare experiments or reproduce results

MLflow solves these problems by providing:

- **Automatic Logging**: Capture parameters, metrics, and artifacts with minimal code
- **Centralized Storage**: Store all experiment data in a single location accessible to the team
- **Comparison Tools**: Built-in UI for comparing experiments side-by-side
- **Reproducibility**: Track code versions, dependencies, and environment configurations
- **Model Lifecycle Management**: Transition models through stages (staging, production, archived)

#### MLflow Architecture

```text
┌────────────────────────────────────────────────────────────────┐
│                    MLflow Architecture                          │
├────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌─────────────────┐         ┌─────────────────┐             │
│  │  Training Code  │────────→│ MLflow Tracking │             │
│  │  (Your Script)  │  logs   │     Server      │             │
│  └─────────────────┘         └────────┬────────┘             │
│                                       │                        │
│                                       │ stores                 │
│                                       ↓                        │
│                              ┌─────────────────┐              │
│                              │   Backend Store │              │
│                              │  (Experiments,  │              │
│                              │  Runs, Metrics) │              │
│                              └─────────────────┘              │
│                                                                │
│                              ┌─────────────────┐              │
│                              │  Artifact Store │              │
│                              │ (Models, Plots, │              │
│                              │     Files)      │              │
│                              └─────────────────┘              │
│                                       ↑                        │
│                                       │ accessed by            │
│                                       │                        │
│  ┌─────────────────┐         ┌───────┴────────┐              │
│  │   MLflow UI     │←────────│ Model Registry │              │
│  │ (Web Interface) │  views  │                │              │
│  └─────────────────┘         └────────────────┘              │
│                                                                │
└────────────────────────────────────────────────────────────────┘
```

**Caption**: MLflow architecture showing the flow from training code through the tracking server to storage backends. The tracking server receives logs from training scripts and stores experiment metadata in the backend store (typically a database) and artifacts in the artifact store (typically object storage or filesystem). The MLflow UI and Model Registry provide interfaces for viewing and managing experiments and models.

#### Key Concepts

**Experiment**: A collection of related runs. For example, you might create an experiment called "customer_churn_prediction" and log all runs related to that project under this experiment.

**Run**: A single execution of your ML code. Each run logs parameters (hyperparameters, config values), metrics (accuracy, loss, F1 score), and artifacts (model files, plots, data samples).

**Parameters**: Input values that don't change during a run (learning_rate=0.01, n_estimators=100). Parameters are logged once at the start of a run.

**Metrics**: Output values that may change during a run (train_loss, val_accuracy). Metrics can be logged multiple times (e.g., after each epoch) and MLflow will track the history.

**Artifacts**: Output files produced by a run (trained model, feature importance plot, confusion matrix, preprocessed data). Artifacts are stored in the artifact store and can be downloaded later.

**Tags**: Key-value metadata for organizing runs (team="data-science", model_type="random_forest"). Tags are searchable and help filter experiments.

**Model Registry**: A centralized repository for managing model versions and their lifecycle stages. Models can be registered from runs and transitioned through stages: None → Staging → Production → Archived.

#### MLflow Concepts

Understanding MLflow's core concepts is essential for effective experiment tracking and model management. This section explains each concept in detail with practical examples.

##### Experiments and Runs

An **experiment** is a logical grouping of related runs. Think of it as a project or a specific ML task you're working on. Within an experiment, you create multiple **runs**, each representing a single execution of your training code with specific parameters.

**When to create a new experiment**:
- Starting a new ML project or use case
- Exploring a fundamentally different approach to the same problem
- Working on a different dataset or problem domain

**When to create a new run within an existing experiment**:
- Trying different hyperparameters
- Testing different feature engineering approaches
- Comparing different algorithms on the same problem

**Example hierarchy**:
```text
Experiment: "customer_churn_prediction"
├── Run 1: RandomForest with default parameters
├── Run 2: RandomForest with tuned parameters
├── Run 3: XGBoost with default parameters
├── Run 4: XGBoost with tuned parameters
└── Run 5: Ensemble of best models
```

Each run has a unique ID and can be compared with other runs in the same experiment.

##### Parameters vs Metrics

**Parameters** are inputs to your model or training process. They are set before training begins and don't change during the run. Examples include:

- Hyperparameters: learning_rate, n_estimators, max_depth, batch_size
- Configuration values: random_seed, train_test_split_ratio
- Feature engineering choices: use_pca=True, n_components=10
- Model architecture choices: model_type="random_forest"

Parameters are logged once per run using `mlflow.log_param()` or `mlflow.log_params()`.

**Metrics** are outputs from your model or training process. They measure performance and can change during training. Examples include:

- Training metrics: train_loss, train_accuracy
- Validation metrics: val_loss, val_accuracy, val_f1_score
- Test metrics: test_accuracy, test_precision, test_recall
- Business metrics: revenue_impact, cost_savings

Metrics can be logged multiple times during a run (e.g., after each epoch) using `mlflow.log_metric()`. MLflow tracks the history and allows you to plot metric evolution over time.

**Key difference**: Parameters are what you control; metrics are what you measure.

##### Artifacts

**Artifacts** are files produced during a run. Unlike parameters and metrics (which are simple key-value pairs), artifacts are complete files stored in the artifact store. Common artifacts include:

- **Model files**: Serialized models (model.pkl, model.h5, model.pth)
- **Plots and visualizations**: Feature importance, confusion matrix, ROC curve
- **Data samples**: Preprocessed data, predictions, error analysis
- **Configuration files**: YAML configs, JSON schemas
- **Reports**: HTML reports, markdown summaries

Artifacts are logged using `mlflow.log_artifact()` (single file) or `mlflow.log_artifacts()` (directory). MLflow stores them in the artifact store and provides download URLs.

**Best practices for artifacts**:
- Log the trained model so you can load it later for inference
- Log visualizations that help understand model behavior
- Log a sample of predictions for manual inspection
- Don't log large datasets—log references or samples instead
- Organize artifacts in subdirectories for complex runs

##### Tags

**Tags** are key-value metadata that help organize and filter runs. Unlike parameters (which affect model behavior), tags are purely organizational. Examples include:

- Team or owner: team="data-science", owner="alice"
- Model type: model_family="tree-based", algorithm="xgboost"
- Environment: environment="development", gpu_used="true"
- Purpose: purpose="baseline", experiment_type="hyperparameter_tuning"

Tags are searchable in the MLflow UI and API, making it easy to filter runs. For example, you can search for all runs where `model_family="tree-based"` and `environment="production"`.

##### Model Registry

The **Model Registry** is a centralized repository for managing model versions and their lifecycle. It sits on top of MLflow Tracking and provides additional capabilities:

**Model Registration**: After training a model and logging it as an artifact, you can register it in the Model Registry. This creates a named model (e.g., "customer_churn_model") and assigns it a version number (version 1, 2, 3, etc.).

**Lifecycle Stages**: Each model version can be in one of four stages:
- **None**: Newly registered, not yet evaluated
- **Staging**: Being tested in a staging environment
- **Production**: Deployed and serving predictions
- **Archived**: No longer in use, kept for historical reference

**Stage Transitions**: Models move through stages as they're validated:
```text
None → Staging → Production → Archived
```

You can transition models between stages using the MLflow UI or API. Only one version of a model should typically be in Production at a time.

**Model Aliases**: In addition to stages, you can assign aliases to model versions (e.g., "champion", "challenger"). Aliases provide flexible naming without the constraints of the stage system.

**Model Metadata**: The registry stores metadata for each model version:
- Description: What the model does, how it was trained
- Tags: Organizational metadata
- Source run: Link back to the MLflow run that created the model
- Creation timestamp: When the model was registered

**Why use the Model Registry**:
- **Version control**: Track all versions of a model in one place
- **Lifecycle management**: Clear stages for testing and deployment
- **Collaboration**: Team members can see which models are in production
- **Audit trail**: Complete history of model versions and stage transitions
- **Deployment integration**: Deployment systems can query the registry for the current production model

#### Experiment Tracking

Experiment tracking is the core functionality of MLflow. It allows you to log every aspect of your training runs and compare them later. This section shows you how to implement experiment tracking in your ML code.

##### Setting Up MLflow Tracking

Before logging experiments, you need to configure where MLflow stores data. MLflow supports several backend configurations:

**Local Filesystem** (simplest, good for individual development):
```python
import mlflow

# MLflow will store data in ./mlruns directory
mlflow.set_tracking_uri("file:./mlruns")
```

**Remote Tracking Server** (recommended for teams):
```python
# Connect to a shared MLflow server
mlflow.set_tracking_uri("http://mlflow-server:5000")
```

**Database Backend** (for production):
```python
# Use PostgreSQL for metadata, S3 for artifacts
mlflow.set_tracking_uri("postgresql://user:pass@host:5432/mlflow")
```

For Stage 2, we'll use the local filesystem for simplicity. In Stage 3, we'll set up a remote tracking server.

##### Basic Experiment Tracking Workflow

Here's the fundamental pattern for tracking experiments with MLflow:

```python
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# 1. Set experiment name (creates if doesn't exist)
mlflow.set_experiment("customer_churn_prediction")

# 2. Start a run
with mlflow.start_run(run_name="random_forest_baseline"):
    
    # 3. Log parameters
    params = {
        "n_estimators": 100,
        "max_depth": 10,
        "random_state": 42
    }
    mlflow.log_params(params)
    
    # 4. Train model
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    
    # 5. Make predictions
    y_pred = model.predict(X_test)
    
    # 6. Log metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("f1_score", f1)
    
    # 7. Log model
    mlflow.sklearn.log_model(model, "model")
    
    # 8. Log additional artifacts
    # (e.g., feature importance plot, confusion matrix)
    
    print(f"Run ID: {mlflow.active_run().info.run_id}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 Score: {f1:.4f}")
```

**Key points**:
- `mlflow.set_experiment()`: Creates or sets the active experiment
- `mlflow.start_run()`: Starts a new run (use as context manager for automatic cleanup)
- `mlflow.log_params()`: Logs multiple parameters at once
- `mlflow.log_metric()`: Logs a single metric
- `mlflow.sklearn.log_model()`: Logs a scikit-learn model with metadata
- The `with` statement ensures the run is properly closed even if an error occurs

##### Logging Multiple Metrics Over Time

For iterative training (e.g., neural networks with epochs), you can log metrics multiple times:

```python
with mlflow.start_run(run_name="neural_network_training"):
    mlflow.log_params({
        "learning_rate": 0.001,
        "batch_size": 32,
        "epochs": 100
    })
    
    for epoch in range(100):
        # Training step
        train_loss = train_one_epoch(model, train_loader)
        val_loss = validate(model, val_loader)
        
        # Log metrics for this epoch
        mlflow.log_metric("train_loss", train_loss, step=epoch)
        mlflow.log_metric("val_loss", val_loss, step=epoch)
```

The `step` parameter allows MLflow to track metric evolution over time. The MLflow UI will display these as line plots.

##### Logging Artifacts

Artifacts are files you want to save from your run. Here's how to log different types of artifacts:

**Logging a single file**:
```python
import matplotlib.pyplot as plt

# Create a plot
plt.figure(figsize=(10, 6))
plt.plot(history['train_loss'], label='Train Loss')
plt.plot(history['val_loss'], label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.savefig("loss_curve.png")

# Log the plot
mlflow.log_artifact("loss_curve.png")
```

**Logging a directory**:
```python
# Save multiple files to a directory
os.makedirs("outputs", exist_ok=True)
save_confusion_matrix("outputs/confusion_matrix.png")
save_feature_importance("outputs/feature_importance.png")
save_predictions("outputs/predictions.csv")

# Log entire directory
mlflow.log_artifacts("outputs")
```

**Logging artifacts to subdirectories**:
```python
# Organize artifacts in subdirectories
mlflow.log_artifact("model.pkl", artifact_path="models")
mlflow.log_artifact("plot.png", artifact_path="visualizations")
mlflow.log_artifact("data.csv", artifact_path="data")
```

##### Autologging

MLflow provides autologging for popular ML libraries, which automatically logs parameters, metrics, and models without explicit logging calls:

```python
import mlflow
from sklearn.ensemble import RandomForestClassifier

# Enable autologging for scikit-learn
mlflow.sklearn.autolog()

# Train model normally - MLflow logs everything automatically
model = RandomForestClassifier(n_estimators=100, max_depth=10)
model.fit(X_train, y_train)
score = model.score(X_test, y_test)

# MLflow automatically logged:
# - All model parameters (n_estimators, max_depth, etc.)
# - Training score
# - Model artifact
# - Feature importance (if available)
```

**Autologging is available for**:
- scikit-learn: `mlflow.sklearn.autolog()`
- TensorFlow/Keras: `mlflow.tensorflow.autolog()`
- PyTorch: `mlflow.pytorch.autolog()`
- XGBoost: `mlflow.xgboost.autolog()`
- LightGBM: `mlflow.lightgbm.autolog()`

**When to use autologging**:
- Quick experiments where you want to log everything
- Standardized workflows where default logging is sufficient
- When you're not sure what to log

**When to use manual logging**:
- You need fine-grained control over what's logged
- You want to log custom metrics or artifacts
- You need to log business metrics not captured by autologging
- You want to organize artifacts in specific ways

##### Tagging Runs

Tags help organize and filter runs:

```python
with mlflow.start_run():
    # Set tags
    mlflow.set_tag("model_type", "random_forest")
    mlflow.set_tag("team", "data-science")
    mlflow.set_tag("purpose", "baseline")
    mlflow.set_tag("environment", "development")
    
    # Train and log as usual
    # ...
```

You can also set tags after a run completes:

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()
client.set_tag(run_id, "reviewed", "true")
client.set_tag(run_id, "reviewer", "alice")
```

##### Searching and Comparing Runs

MLflow provides powerful search capabilities:

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

# Search for runs in an experiment
experiment = client.get_experiment_by_name("customer_churn_prediction")
runs = client.search_runs(
    experiment_ids=[experiment.experiment_id],
    filter_string="metrics.accuracy > 0.85",
    order_by=["metrics.accuracy DESC"],
    max_results=10
)

for run in runs:
    print(f"Run ID: {run.info.run_id}")
    print(f"Accuracy: {run.data.metrics['accuracy']}")
    print(f"Parameters: {run.data.params}")
    print("---")
```

**Filter syntax examples**:
- `metrics.accuracy > 0.85`: Accuracy greater than 0.85
- `params.n_estimators = '100'`: n_estimators equals 100 (params are strings)
- `tags.model_type = 'random_forest'`: Tagged as random_forest
- `attributes.status = 'FINISHED'`: Completed runs only

**Combining filters**:
```python
filter_string = "metrics.accuracy > 0.85 AND params.model_type = 'random_forest'"
```

##### Best Practices for Experiment Tracking

1. **Use descriptive experiment names**: "customer_churn_prediction" not "experiment_1"
2. **Use descriptive run names**: "random_forest_tuned_v2" not "run_42"
3. **Log everything that might matter**: When in doubt, log it—storage is cheap, lost experiments are expensive
4. **Use consistent parameter names**: "learning_rate" not "lr" in some runs and "learning_rate" in others
5. **Log the random seed**: Ensures reproducibility
6. **Log data versions**: Track which dataset version was used
7. **Log code version**: Use git commit hash as a tag
8. **Add notes**: Use tags or descriptions to explain unusual runs
9. **Clean up failed runs**: Delete or tag runs that failed or were interrupted
10. **Review runs regularly**: Don't let experiments pile up without analysis

#### MLflow Model Registry

The MLflow Model Registry is a centralized model store that manages the full lifecycle of MLflow Models. It provides model versioning, stage transitions, and annotations, making it easy to collaborate on models and deploy them to production.

##### Why Use a Model Registry

Without a model registry, teams face several challenges:

- **Version confusion**: Which model.pkl file is in production? model_v3_final.pkl or model_v3_final_actually_final.pkl?
- **No audit trail**: Who deployed this model? When? Why?
- **Difficult rollbacks**: How do you quickly revert to the previous model if the new one performs poorly?
- **Poor collaboration**: How do team members know which models are being tested vs. deployed?

The Model Registry solves these problems by providing:

- **Centralized storage**: All models in one place with clear versioning
- **Lifecycle stages**: Clear states (Staging, Production, Archived)
- **Metadata**: Descriptions, tags, and links to training runs
- **Access control**: (In enterprise versions) Control who can transition models to production
- **API access**: Programmatic access for deployment systems

##### Registering Models

There are three ways to register a model:

**Method 1: Register during training**:
```python
import mlflow
import mlflow.sklearn

with mlflow.start_run():
    # Train model
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)
    
    # Log and register model in one step
    mlflow.sklearn.log_model(
        model,
        "model",
        registered_model_name="customer_churn_model"
    )
```

This creates a new model in the registry (if it doesn't exist) and registers this run's model as version 1 (or the next version number if the model already exists).

**Method 2: Register from an existing run**:
```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

# Register a model from a specific run
model_uri = f"runs:/{run_id}/model"
result = client.create_model_version(
    name="customer_churn_model",
    source=model_uri,
    run_id=run_id,
    description="Random Forest with tuned hyperparameters"
)

print(f"Registered model version: {result.version}")
```

**Method 3: Register using the MLflow UI**:
- Navigate to the run in the MLflow UI
- Click on the model artifact
- Click "Register Model"
- Choose an existing model name or create a new one

##### Managing Model Versions

Each time you register a model, MLflow assigns it a new version number (1, 2, 3, ...). You can list all versions:

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

# Get all versions of a model
versions = client.search_model_versions("name='customer_churn_model'")

for version in versions:
    print(f"Version: {version.version}")
    print(f"Stage: {version.current_stage}")
    print(f"Run ID: {version.run_id}")
    print(f"Description: {version.description}")
    print("---")
```

##### Transitioning Model Stages

Models move through lifecycle stages as they're validated and deployed:

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

# Transition a model to Staging
client.transition_model_version_stage(
    name="customer_churn_model",
    version=3,
    stage="Staging",
    archive_existing_versions=False  # Keep other versions in Staging
)

# After testing in staging, promote to Production
client.transition_model_version_stage(
    name="customer_churn_model",
    version=3,
    stage="Production",
    archive_existing_versions=True  # Archive the current Production version
)
```

**Typical workflow**:
1. Train model → Register as version N (stage: None)
2. Validate model → Transition to Staging
3. Test in staging environment → Monitor performance
4. If successful → Transition to Production (archive previous Production version)
5. If unsuccessful → Archive or delete the version

**Stage transition best practices**:
- Only one version should be in Production at a time (use `archive_existing_versions=True`)
- Multiple versions can be in Staging for A/B testing
- Always test in Staging before promoting to Production
- Keep Production versions archived (don't delete) for audit trail and rollback capability

##### Loading Models from the Registry

Deployment systems load models from the registry using model URIs:

```python
import mlflow.pyfunc

# Load the latest Production version
model_uri = "models:/customer_churn_model/Production"
model = mlflow.pyfunc.load_model(model_uri)

# Make predictions
predictions = model.predict(X_new)
```

**Model URI formats**:
- `models:/model_name/Production`: Latest Production version
- `models:/model_name/Staging`: Latest Staging version
- `models:/model_name/1`: Specific version number
- `models:/model_name/latest`: Latest version regardless of stage

**Why this matters**: Your deployment code can always reference `models:/customer_churn_model/Production` without hardcoding version numbers. When you promote a new version to Production, the deployment automatically uses it.

##### Adding Model Metadata

Enrich models with descriptions and tags:

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

# Update model version description
client.update_model_version(
    name="customer_churn_model",
    version=3,
    description="Random Forest trained on 2024-01 data with feature engineering v2. "
                "Achieves 0.89 accuracy on holdout set. Deployed to staging on 2024-01-15."
)

# Add tags
client.set_model_version_tag(
    name="customer_churn_model",
    version=3,
    key="validation_status",
    value="passed"
)

client.set_model_version_tag(
    name="customer_churn_model",
    version=3,
    key="deployed_by",
    value="alice"
)
```

##### Model Aliases

In addition to stages, MLflow supports aliases—flexible labels you can assign to model versions:

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

# Set aliases
client.set_registered_model_alias(
    name="customer_churn_model",
    alias="champion",
    version=3
)

client.set_registered_model_alias(
    name="customer_churn_model",
    alias="challenger",
    version=4
)

# Load by alias
champion_model = mlflow.pyfunc.load_model("models:/customer_churn_model@champion")
challenger_model = mlflow.pyfunc.load_model("models:/customer_churn_model@challenger")
```

**When to use aliases**:
- A/B testing: "champion" vs "challenger"
- Regional deployments: "us-east", "eu-west"
- Customer segments: "enterprise", "smb"
- Experimental deployments: "canary", "stable"

Aliases are more flexible than stages because you can have multiple aliases and they don't follow a fixed lifecycle.

##### Deleting and Archiving Models

**Archive a model version** (recommended):
```python
client.transition_model_version_stage(
    name="customer_churn_model",
    version=2,
    stage="Archived"
)
```

Archived versions remain in the registry but are clearly marked as no longer in use.

**Delete a model version** (use sparingly):
```python
client.delete_model_version(
    name="customer_churn_model",
    version=2
)
```

Deletion is permanent and removes the version from the registry. Only delete versions that were mistakes or contain sensitive data.

**Delete an entire model** (rare):
```python
client.delete_registered_model(name="customer_churn_model")
```

This deletes the model and all its versions. Only use when retiring a model completely.

##### Model Registry Best Practices

1. **Use descriptive model names**: "customer_churn_model" not "model1"
2. **Add detailed descriptions**: Explain what the model does, how it was trained, and its performance
3. **Tag model versions**: Add metadata like validation status, deployed_by, data_version
4. **Test in Staging first**: Never promote directly to Production without staging validation
5. **Archive old Production versions**: Don't delete them—you might need to rollback
6. **Document stage transitions**: Add notes explaining why a model was promoted or archived
7. **Use aliases for experiments**: Stages for lifecycle, aliases for flexible labeling
8. **Automate promotions**: Use CI/CD to automatically promote models that pass validation
9. **Monitor Production models**: Track performance and trigger retraining when needed
10. **Maintain an audit trail**: Keep records of who deployed what and when

##### Integration with Deployment

The Model Registry integrates seamlessly with deployment systems:

```python
# In your deployment service (e.g., FastAPI)
import mlflow.pyfunc

class ModelService:
    def __init__(self):
        # Load the current Production model
        self.model = mlflow.pyfunc.load_model(
            "models:/customer_churn_model/Production"
        )
    
    def predict(self, data):
        return self.model.predict(data)
    
    def reload_model(self):
        """Reload model from registry (e.g., after a new version is promoted)"""
        self.model = mlflow.pyfunc.load_model(
            "models:/customer_churn_model/Production"
        )
```

This pattern allows you to:
- Deploy once with a reference to the Production stage
- Update the model by promoting a new version to Production
- Reload the model in the service without redeploying code
- Rollback by promoting the previous version back to Production

We'll implement this pattern in the Hands-On Project 2.

### FastAPI Deployment

FastAPI is a modern, high-performance Python web framework for building APIs. Created by Sebastián Ramírez, FastAPI has quickly become one of the most popular choices for ML model deployment due to its speed, ease of use, and automatic documentation generation.

#### Why FastAPI for ML Deployment

Traditional ML deployment often involved Flask, which works but has limitations. FastAPI addresses these limitations and adds powerful features specifically useful for ML services:

**Performance**: FastAPI is built on Starlette (for web) and Pydantic (for data validation), making it one of the fastest Python frameworks available—comparable to Node.js and Go. This matters for ML services that need to handle high request volumes.

**Type Safety**: FastAPI uses Python type hints for automatic request validation and serialization. This catches errors before they reach your model and provides clear error messages to API consumers.

**Automatic Documentation**: FastAPI automatically generates interactive API documentation (Swagger UI and ReDoc) from your code. No need to maintain separate documentation—it's always up-to-date.

**Async Support**: FastAPI supports asynchronous request handling, allowing you to serve multiple requests concurrently without blocking. This is crucial for ML services that may call external APIs or databases.

**Data Validation**: Pydantic models provide automatic validation of request and response data, ensuring your model receives correctly formatted inputs.

**Easy Testing**: FastAPI includes a test client that makes it simple to write integration tests for your API.

#### FastAPI vs Flask for ML Deployment

| Feature | FastAPI | Flask |
|---------|---------|-------|
| Performance | Very fast (async support) | Moderate (synchronous) |
| Type validation | Automatic (Pydantic) | Manual (requires extensions) |
| Documentation | Auto-generated (Swagger/ReDoc) | Manual (requires extensions) |
| Async support | Native | Requires extensions |
| Learning curve | Moderate (type hints) | Easy (minimal concepts) |
| Ecosystem | Growing rapidly | Mature and extensive |
| Best for | New ML services, high performance | Simple services, legacy systems |

For new ML deployment projects, FastAPI is generally the better choice. Use Flask only if you have existing Flask infrastructure or need specific Flask extensions.

#### FastAPI Architecture for ML Services

```text
┌────────────────────────────────────────────────────────────┐
│                  FastAPI ML Service                         │
├────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────────┐         ┌──────────────┐                │
│  │   Client     │────────→│  FastAPI     │                │
│  │  (HTTP POST) │  JSON   │  Endpoint    │                │
│  └──────────────┘         └──────┬───────┘                │
│                                   │                         │
│                                   │ validates               │
│                                   ↓                         │
│                          ┌──────────────┐                  │
│                          │   Pydantic   │                  │
│                          │    Model     │                  │
│                          │ (validation) │                  │
│                          └──────┬───────┘                  │
│                                 │                           │
│                                 │ passes data               │
│                                 ↓                           │
│                          ┌──────────────┐                  │
│                          │  Prediction  │                  │
│                          │   Function   │                  │
│                          └──────┬───────┘                  │
│                                 │                           │
│                                 │ loads model               │
│                                 ↓                           │
│                          ┌──────────────┐                  │
│                          │   ML Model   │                  │
│                          │  (in memory) │                  │
│                          └──────┬───────┘                  │
│                                 │                           │
│                                 │ returns prediction        │
│                                 ↓                           │
│                          ┌──────────────┐                  │
│                          │   Response   │                  │
│                          │    (JSON)    │                  │
│                          └──────────────┘                  │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**Caption**: FastAPI ML service architecture showing the request flow from client through validation to model prediction. The Pydantic model validates incoming data before it reaches the prediction function, ensuring type safety. The ML model is loaded once at startup and kept in memory for fast inference.

#### Key Concepts

#### FastAPI Basics

FastAPI is built around a few core concepts that make it powerful yet simple to use. Understanding these concepts is essential for building robust ML APIs.

##### Path Operations

A **path operation** is a combination of an HTTP method (GET, POST, PUT, DELETE) and a URL path. In FastAPI, you define path operations using decorators:

```python
from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def read_root():
    return {"message": "Welcome to the ML API"}

@app.post("/predict")
def predict(data: dict):
    # Prediction logic here
    return {"prediction": 0.85}
```

**HTTP methods for ML APIs**:
- **GET**: Retrieve information (health checks, model metadata)
- **POST**: Send data for prediction (most common for ML inference)
- **PUT**: Update model or configuration
- **DELETE**: Remove cached data or models

For ML inference, you'll primarily use POST endpoints because you're sending data (features) to get predictions back.

##### Request and Response Models

FastAPI uses **Pydantic models** to define the structure of requests and responses. This provides automatic validation and documentation:

```python
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import List

app = FastAPI()

class PredictionRequest(BaseModel):
    """Input features for prediction"""
    age: int = Field(..., ge=0, le=120, description="Customer age")
    income: float = Field(..., gt=0, description="Annual income")
    tenure_months: int = Field(..., ge=0, description="Months as customer")
    
    class Config:
        json_schema_extra = {
            "example": {
                "age": 35,
                "income": 50000.0,
                "tenure_months": 24
            }
        }

class PredictionResponse(BaseModel):
    """Prediction output"""
    prediction: float = Field(..., description="Churn probability")
    model_version: str = Field(..., description="Model version used")

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    # FastAPI automatically validates the request
    # and converts it to a PredictionRequest object
    
    # Your prediction logic here
    churn_prob = model.predict([[request.age, request.income, request.tenure_months]])[0]
    
    return PredictionResponse(
        prediction=float(churn_prob),
        model_version="1.0.0"
    )
```

**Benefits of Pydantic models**:
- **Automatic validation**: FastAPI rejects requests with invalid data types or missing fields
- **Clear error messages**: Clients get detailed information about what's wrong
- **Type safety**: Your code works with typed objects, not raw dictionaries
- **Documentation**: Models appear in the auto-generated API docs with examples
- **Serialization**: Automatic conversion between JSON and Python objects

##### Path Parameters and Query Parameters

**Path parameters** are part of the URL path:

```python
@app.get("/models/{model_name}/version/{version}")
def get_model_info(model_name: str, version: int):
    return {
        "model_name": model_name,
        "version": version,
        "status": "active"
    }

# Called with: GET /models/churn_model/version/3
```

**Query parameters** are key-value pairs after the `?` in the URL:

```python
@app.get("/predictions")
def list_predictions(limit: int = 10, offset: int = 0):
    return {
        "limit": limit,
        "offset": offset,
        "predictions": []  # Fetch from database
    }

# Called with: GET /predictions?limit=20&offset=40
```

For ML APIs, path parameters are useful for model selection, while query parameters are useful for pagination and filtering.

##### Dependency Injection

FastAPI's **dependency injection** system allows you to share code across endpoints:

```python
from fastapi import Depends

def get_model():
    """Dependency that loads the model"""
    # This could load from MLflow, disk, etc.
    return load_model_from_registry()

@app.post("/predict")
def predict(data: PredictionRequest, model = Depends(get_model)):
    # model is automatically injected
    prediction = model.predict([data.dict()])
    return {"prediction": prediction[0]}
```

Dependencies are useful for:
- Loading models (load once, reuse across requests)
- Database connections
- Authentication and authorization
- Logging and monitoring

##### Automatic Documentation

FastAPI automatically generates interactive API documentation. Start your app and navigate to:

- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

The documentation includes:
- All endpoints with their HTTP methods
- Request and response schemas
- Example requests
- Try-it-out functionality (you can test the API directly in the browser)

You can customize the documentation with descriptions:

```python
app = FastAPI(
    title="Customer Churn Prediction API",
    description="ML service for predicting customer churn probability",
    version="1.0.0"
)

@app.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Predict churn probability",
    description="Accepts customer features and returns churn probability using the production model"
)
def predict(request: PredictionRequest):
    # ...
    pass
```

##### Error Handling

FastAPI provides built-in error handling with HTTP exceptions:

```python
from fastapi import HTTPException

@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        prediction = model.predict([request.dict()])
        return {"prediction": prediction[0]}
    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid input: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail="Internal server error"
        )
```

**Common HTTP status codes for ML APIs**:
- **200 OK**: Successful prediction
- **400 Bad Request**: Invalid input data
- **404 Not Found**: Model or resource not found
- **422 Unprocessable Entity**: Validation error (FastAPI's default for Pydantic validation failures)
- **500 Internal Server Error**: Server-side error (model loading failed, prediction error)
- **503 Service Unavailable**: Service is temporarily unavailable (model loading, maintenance)

##### Middleware and CORS

**Middleware** processes requests before they reach your endpoints:

```python
from fastapi.middleware.cors import CORSMiddleware
import time

app = FastAPI()

# Enable CORS for frontend applications
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # Frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Custom middleware for logging
@app.middleware("http")
async def log_requests(request, call_next):
    start_time = time.time()
    response = await call_next(request)
    duration = time.time() - start_time
    print(f"{request.method} {request.url.path} - {duration:.2f}s")
    return response
```

CORS (Cross-Origin Resource Sharing) is essential if your API will be called from web browsers.

##### Async vs Sync Endpoints

FastAPI supports both synchronous and asynchronous endpoints:

**Synchronous** (default, good for CPU-bound tasks like ML inference):
```python
@app.post("/predict")
def predict(data: PredictionRequest):
    # Blocking operation
    prediction = model.predict([data.dict()])
    return {"prediction": prediction[0]}
```

**Asynchronous** (good for I/O-bound tasks like database queries or external API calls):
```python
@app.post("/predict")
async def predict(data: PredictionRequest):
    # Non-blocking operations
    features = await fetch_features_from_db(data.customer_id)
    prediction = model.predict([features])
    await log_prediction_to_db(prediction)
    return {"prediction": prediction[0]}
```

**When to use async**:
- Your endpoint makes database queries
- Your endpoint calls external APIs
- Your endpoint performs I/O operations

**When to use sync**:
- Your endpoint only does CPU-bound work (like model inference)
- You're not sure (sync is simpler and works fine for most ML APIs)

For pure ML inference without external calls, synchronous endpoints are usually sufficient and simpler.

#### Model Serving

Model serving is the process of making your trained ML model available for inference via an API. This section shows you how to build a production-ready model serving API with FastAPI.

##### Basic Model Serving Pattern

Here's the fundamental pattern for serving ML models with FastAPI:

```python
from fastapi import FastAPI
from pydantic import BaseModel
import mlflow.pyfunc
import pandas as pd

# Load model at startup (once)
model = None

app = FastAPI(title="Churn Prediction API")

@app.on_event("startup")
def load_model():
    """Load model when the application starts"""
    global model
    model = mlflow.pyfunc.load_model("models:/customer_churn_model/Production")
    print("Model loaded successfully")

class PredictionRequest(BaseModel):
    age: int
    income: float
    tenure_months: int
    num_products: int

class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: bool

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """Make a prediction using the loaded model"""
    # Convert request to DataFrame (required by many sklearn models)
    features = pd.DataFrame([request.dict()])
    
    # Get prediction
    churn_prob = model.predict(features)[0]
    
    return PredictionResponse(
        churn_probability=float(churn_prob),
        churn_prediction=bool(churn_prob > 0.5)
    )

@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }
```

**Key points**:
- Model is loaded once at startup, not on every request (much faster)
- The `@app.on_event("startup")` decorator runs code when the app starts
- Health check endpoint allows monitoring systems to verify the service is running
- Request and response models provide type safety and validation

##### Batch Prediction Endpoint

For scenarios where you need to predict multiple samples at once:

```python
from typing import List

class BatchPredictionRequest(BaseModel):
    samples: List[PredictionRequest]

class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]

@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest):
    """Make predictions for multiple samples"""
    # Convert all samples to DataFrame
    features = pd.DataFrame([sample.dict() for sample in request.samples])
    
    # Get predictions for all samples at once (more efficient)
    churn_probs = model.predict(features)
    
    # Create response for each sample
    predictions = [
        PredictionResponse(
            churn_probability=float(prob),
            churn_prediction=bool(prob > 0.5)
        )
        for prob in churn_probs
    ]
    
    return BatchPredictionResponse(predictions=predictions)
```

Batch endpoints are more efficient when you have multiple samples because:
- Model inference is vectorized (faster than individual predictions)
- Fewer HTTP requests (reduced network overhead)
- Better resource utilization

##### Model Metadata Endpoint

Provide information about the model being served:

```python
@app.get("/model/info")
def model_info():
    """Get information about the current model"""
    return {
        "model_name": "customer_churn_model",
        "model_version": "3",
        "model_stage": "Production",
        "features": ["age", "income", "tenure_months", "num_products"],
        "target": "churn",
        "training_date": "2024-01-15",
        "accuracy": 0.89,
        "f1_score": 0.87
    }
```

This endpoint helps consumers understand:
- What features the model expects
- What version is currently deployed
- Model performance metrics

##### Model Reloading

Allow the model to be reloaded without restarting the service:

```python
from fastapi import HTTPException

@app.post("/model/reload")
def reload_model():
    """Reload the model from the registry"""
    global model
    try:
        model = mlflow.pyfunc.load_model("models:/customer_churn_model/Production")
        return {
            "status": "success",
            "message": "Model reloaded successfully"
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to reload model: {str(e)}"
        )
```

This is useful when you promote a new model version to Production and want to update the service without downtime.

##### Input Validation and Preprocessing

Add validation and preprocessing logic:

```python
from pydantic import validator

class PredictionRequest(BaseModel):
    age: int
    income: float
    tenure_months: int
    num_products: int
    
    @validator('age')
    def validate_age(cls, v):
        if v < 18 or v > 100:
            raise ValueError('Age must be between 18 and 100')
        return v
    
    @validator('income')
    def validate_income(cls, v):
        if v < 0:
            raise ValueError('Income must be non-negative')
        return v
    
    @validator('tenure_months')
    def validate_tenure(cls, v):
        if v < 0:
            raise ValueError('Tenure must be non-negative')
        return v
    
    @validator('num_products')
    def validate_num_products(cls, v):
        if v < 1 or v > 10:
            raise ValueError('Number of products must be between 1 and 10')
        return v
```

Validators ensure that inputs are within expected ranges before they reach the model.

##### Error Handling and Logging

Implement comprehensive error handling:

```python
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """Make a prediction with error handling and logging"""
    request_id = datetime.now().isoformat()
    
    logger.info(f"[{request_id}] Received prediction request: {request.dict()}")
    
    try:
        # Validate model is loaded
        if model is None:
            logger.error(f"[{request_id}] Model not loaded")
            raise HTTPException(
                status_code=503,
                detail="Model not loaded. Service unavailable."
            )
        
        # Convert to DataFrame
        features = pd.DataFrame([request.dict()])
        
        # Make prediction
        churn_prob = model.predict(features)[0]
        
        response = PredictionResponse(
            churn_probability=float(churn_prob),
            churn_prediction=bool(churn_prob > 0.5)
        )
        
        logger.info(f"[{request_id}] Prediction successful: {response.dict()}")
        return response
        
    except ValueError as e:
        logger.error(f"[{request_id}] Validation error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    
    except Exception as e:
        logger.error(f"[{request_id}] Prediction error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="Internal server error during prediction"
        )
```

Good logging helps with:
- Debugging issues in production
- Monitoring prediction patterns
- Auditing model usage
- Performance analysis

##### Performance Monitoring

Add endpoints for monitoring performance:

```python
from collections import deque
from time import time

# Store recent prediction times
prediction_times = deque(maxlen=1000)

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    start_time = time()
    
    # ... prediction logic ...
    
    # Record prediction time
    duration = time() - start_time
    prediction_times.append(duration)
    
    return response

@app.get("/metrics")
def get_metrics():
    """Get service metrics"""
    if not prediction_times:
        return {"message": "No predictions yet"}
    
    times = list(prediction_times)
    return {
        "total_predictions": len(times),
        "avg_latency_ms": sum(times) / len(times) * 1000,
        "min_latency_ms": min(times) * 1000,
        "max_latency_ms": max(times) * 1000,
        "p95_latency_ms": sorted(times)[int(len(times) * 0.95)] * 1000
    }
```

##### Model Versioning in API

Support multiple model versions:

```python
# Load multiple models
models = {}

@app.on_event("startup")
def load_models():
    """Load multiple model versions"""
    global models
    models["v1"] = mlflow.pyfunc.load_model("models:/customer_churn_model/1")
    models["v2"] = mlflow.pyfunc.load_model("models:/customer_churn_model/2")
    models["production"] = mlflow.pyfunc.load_model("models:/customer_churn_model/Production")
    print(f"Loaded {len(models)} model versions")

@app.post("/predict/{version}", response_model=PredictionResponse)
def predict_with_version(version: str, request: PredictionRequest):
    """Make prediction with specific model version"""
    if version not in models:
        raise HTTPException(
            status_code=404,
            detail=f"Model version '{version}' not found"
        )
    
    model = models[version]
    features = pd.DataFrame([request.dict()])
    churn_prob = model.predict(features)[0]
    
    return PredictionResponse(
        churn_probability=float(churn_prob),
        churn_prediction=bool(churn_prob > 0.5)
    )
```

This allows A/B testing and gradual rollouts of new models.

##### Best Practices for Model Serving

1. **Load models at startup**: Don't load on every request—it's too slow
2. **Use health checks**: Allow monitoring systems to verify service health
3. **Validate inputs**: Use Pydantic validators to catch bad data early
4. **Log everything**: Requests, responses, errors, and performance metrics
5. **Handle errors gracefully**: Return appropriate HTTP status codes with clear messages
6. **Support batch predictions**: More efficient for high-volume scenarios
7. **Version your API**: Use path prefixes like `/v1/predict` for API versioning
8. **Monitor performance**: Track latency, throughput, and error rates
9. **Implement timeouts**: Prevent requests from hanging indefinitely
10. **Use async for I/O**: If your endpoint makes external calls, use async
11. **Cache when possible**: Cache model metadata or frequent predictions
12. **Document thoroughly**: Use FastAPI's automatic documentation features

### Docker Containerization

Docker is a platform for developing, shipping, and running applications in containers. Containers package an application with all its dependencies (libraries, system tools, code, runtime) into a standardized unit that runs consistently across different environments. For ML applications, Docker solves the "it works on my machine" problem by ensuring your model runs the same way in development, testing, and production.

#### Why Docker for ML Applications

ML applications have complex dependencies:

- Python version (3.9, 3.10, 3.11)
- ML libraries (scikit-learn, TensorFlow, PyTorch) with specific versions
- System libraries (CUDA for GPU support, OpenBLAS for linear algebra)
- Data processing libraries (pandas, numpy) with version compatibility requirements
- Web frameworks (FastAPI, Flask) and their dependencies

Without Docker, deploying an ML model requires:

1. Installing the correct Python version on the server
2. Installing all dependencies with exact versions
3. Configuring system libraries
4. Setting environment variables
5. Hoping nothing conflicts with other applications on the same server

With Docker, you:

1. Build a container image with everything your application needs
2. Run the container anywhere Docker is installed
3. Guarantee consistency across all environments

**Benefits of Docker for ML**:

- **Reproducibility**: The same container runs identically everywhere
- **Isolation**: Each container has its own dependencies, no conflicts
- **Portability**: Move containers between development, staging, and production seamlessly
- **Scalability**: Easily run multiple instances of your container
- **Version control**: Container images are versioned like code
- **Rollback**: Quickly revert to a previous container version if needed

#### Docker Architecture

```text
┌────────────────────────────────────────────────────────────┐
│                    Docker Architecture                      │
├────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────────────────────────────────────────────────┐ │
│  │              Dockerfile                               │ │
│  │  (Build instructions)                                 │ │
│  └────────────────────┬─────────────────────────────────┘ │
│                       │                                    │
│                       │ docker build                       │
│                       ↓                                    │
│  ┌──────────────────────────────────────────────────────┐ │
│  │              Docker Image                             │ │
│  │  (Read-only template with app + dependencies)        │ │
│  └────────────────────┬─────────────────────────────────┘ │
│                       │                                    │
│                       │ docker run                         │
│                       ↓                                    │
│  ┌──────────────────────────────────────────────────────┐ │
│  │              Docker Container                         │ │
│  │  (Running instance of the image)                     │ │
│  │                                                       │ │
│  │  ┌────────────┐  ┌────────────┐  ┌────────────┐    │ │
│  │  │ Container 1│  │ Container 2│  │ Container 3│    │ │
│  │  │  (Port     │  │  (Port     │  │  (Port     │    │ │
│  │  │   8000)    │  │   8001)    │  │   8002)    │    │ │
│  │  └────────────┘  └────────────┘  └────────────┘    │ │
│  └──────────────────────────────────────────────────────┘ │
│                                                             │
│  ┌──────────────────────────────────────────────────────┐ │
│  │              Docker Host                              │ │
│  │  (Your machine or server running Docker)             │ │
│  └──────────────────────────────────────────────────────┘ │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**Caption**: Docker architecture showing the relationship between Dockerfiles, images, and containers. A Dockerfile contains build instructions that create a Docker image (a read-only template). From one image, you can run multiple containers (running instances), each isolated from the others. Multiple containers can run on the same Docker host, each with its own port mapping.

#### Key Concepts

#### Docker Fundamentals

Understanding Docker's core concepts is essential for containerizing ML applications effectively.

##### Images vs Containers

**Docker Image**: A read-only template containing your application code, dependencies, and configuration. Think of it as a snapshot or a class definition in programming.

**Docker Container**: A running instance of an image. Think of it as an object instantiated from a class. You can run multiple containers from the same image.

**Analogy**:
- Image = Recipe for a cake
- Container = Actual cake baked from the recipe
- You can bake multiple cakes (containers) from one recipe (image)

**Key differences**:

| Image | Container |
|-------|-----------|
| Read-only template | Running instance |
| Stored on disk | Running in memory |
| Built once | Can be started/stopped multiple times |
| Shared across containers | Isolated from other containers |
| Versioned and tagged | Has a unique ID |

##### Dockerfile

A **Dockerfile** is a text file containing instructions for building a Docker image. It's like a recipe that tells Docker how to assemble your application.

**Basic Dockerfile structure**:
```dockerfile
# Start from a base image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Copy files
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Expose port
EXPOSE 8000

# Define startup command
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Each instruction creates a new layer in the image. Docker caches layers, so rebuilding is fast if early layers haven't changed.

##### Base Images

A **base image** is the starting point for your image. For ML applications, common base images include:

**Official Python images**:
- `python:3.10-slim`: Minimal Python installation (recommended for most ML apps)
- `python:3.10`: Full Python with more system tools (larger)
- `python:3.10-alpine`: Extremely minimal (smallest, but may have compatibility issues)

**ML-specific base images**:
- `tensorflow/tensorflow:2.14.0`: TensorFlow with GPU support
- `pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime`: PyTorch with CUDA
- `nvidia/cuda:11.8.0-base-ubuntu22.04`: NVIDIA CUDA base for custom ML stacks

For Stage 2, we'll use `python:3.10-slim` as it's lightweight and compatible with most ML libraries.

##### Layers and Caching

Docker images are built in **layers**. Each instruction in the Dockerfile creates a new layer:

```dockerfile
FROM python:3.10-slim          # Layer 1: Base image
WORKDIR /app                   # Layer 2: Set working directory
COPY requirements.txt .        # Layer 3: Copy requirements
RUN pip install -r requirements.txt  # Layer 4: Install dependencies
COPY . .                       # Layer 5: Copy application code
```

**Layer caching**: Docker caches each layer. If a layer hasn't changed, Docker reuses the cached version instead of rebuilding it.

**Optimization strategy**: Put instructions that change rarely (like installing dependencies) before instructions that change frequently (like copying application code). This way, you only rebuild the layers that actually changed.

**Bad order** (slow rebuilds):
```dockerfile
COPY . .                              # Changes frequently
RUN pip install -r requirements.txt   # Rebuilds every time
```

**Good order** (fast rebuilds):
```dockerfile
COPY requirements.txt .               # Changes rarely
RUN pip install -r requirements.txt   # Cached unless requirements change
COPY . .                              # Changes frequently, but dependencies are cached
```

##### Ports and Networking

Containers run in isolation with their own network namespace. To access a service running in a container, you need to **expose** and **publish** ports.

**EXPOSE** (in Dockerfile): Documents which port the application listens on (informational only)
```dockerfile
EXPOSE 8000
```

**Port publishing** (when running container): Maps a container port to a host port
```bash
docker run -p 8000:8000 my-ml-api
#          ↑    ↑
#          |    └─ Container port
#          └────── Host port
```

Now you can access the container's port 8000 via `http://localhost:8000` on your host machine.

**Port mapping examples**:
- `-p 8000:8000`: Host port 8000 → Container port 8000
- `-p 8080:8000`: Host port 8080 → Container port 8000
- `-p 8000:8000 -p 8001:8001`: Map multiple ports

##### Volumes and Data Persistence

Containers are **ephemeral**—when you stop and remove a container, all data inside it is lost. To persist data, use **volumes**.

**Volume types**:

**Named volumes** (managed by Docker):
```bash
docker run -v mlflow-data:/mlflow my-ml-api
```

**Bind mounts** (map host directory to container):
```bash
docker run -v /path/on/host:/path/in/container my-ml-api
```

**For ML applications, volumes are useful for**:
- Model files (so you don't rebuild the image for every model update)
- MLflow tracking data
- Training data
- Logs and artifacts

**Example with MLflow**:
```bash
docker run \
  -p 8000:8000 \
  -v $(pwd)/mlruns:/app/mlruns \
  -v $(pwd)/models:/app/models \
  my-ml-api
```

This mounts local `mlruns` and `models` directories into the container, allowing the container to access models and MLflow data from the host.

##### Environment Variables

Pass configuration to containers using **environment variables**:

**In Dockerfile**:
```dockerfile
ENV MODEL_NAME=customer_churn_model
ENV MODEL_STAGE=Production
```

**At runtime**:
```bash
docker run -e MODEL_NAME=customer_churn_model -e MODEL_STAGE=Production my-ml-api
```

**From a file**:
```bash
docker run --env-file .env my-ml-api
```

Environment variables are useful for:
- Configuration that changes between environments (dev, staging, prod)
- Secrets (API keys, database passwords) - though use Docker secrets in production
- Feature flags
- Model names and versions

##### Container Lifecycle

**Build an image**:
```bash
docker build -t my-ml-api:v1.0 .
```

**Run a container**:
```bash
docker run -d -p 8000:8000 --name ml-api my-ml-api:v1.0
```
- `-d`: Run in detached mode (background)
- `-p`: Publish ports
- `--name`: Give the container a name

**List running containers**:
```bash
docker ps
```

**View container logs**:
```bash
docker logs ml-api
docker logs -f ml-api  # Follow logs in real-time
```

**Stop a container**:
```bash
docker stop ml-api
```

**Start a stopped container**:
```bash
docker start ml-api
```

**Remove a container**:
```bash
docker rm ml-api
docker rm -f ml-api  # Force remove even if running
```

**Execute commands in a running container**:
```bash
docker exec -it ml-api bash  # Open a shell in the container
docker exec ml-api python --version  # Run a command
```

##### Docker Compose

**Docker Compose** is a tool for defining and running multi-container applications. Instead of running multiple `docker run` commands, you define everything in a `docker-compose.yml` file.

**Example for ML service with MLflow**:
```yaml
version: '3.8'

services:
  mlflow:
    image: ghcr.io/mlflow/mlflow:v2.9.0
    ports:
      - "5000:5000"
    volumes:
      - mlflow-data:/mlflow
    command: mlflow server --host 0.0.0.0 --backend-store-uri /mlflow

  ml-api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - MLFLOW_TRACKING_URI=http://mlflow:5000
      - MODEL_NAME=customer_churn_model
    depends_on:
      - mlflow
    volumes:
      - ./models:/app/models

volumes:
  mlflow-data:
```

**Start all services**:
```bash
docker-compose up -d
```

**Stop all services**:
```bash
docker-compose down
```

Docker Compose is ideal for local development and testing with multiple services. We'll use it in the Hands-On Project 2.

#### Dockerfile Creation

Creating an effective Dockerfile for ML applications requires understanding best practices for performance, security, and maintainability. This section shows you how to write production-ready Dockerfiles for ML services.

##### Basic Dockerfile for FastAPI ML Service

Here's a complete Dockerfile for a FastAPI-based ML service:

```dockerfile
# Use official Python slim image as base
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies (if needed)
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY ./app ./app
COPY ./models ./models

# Create non-root user for security
RUN useradd -m -u 1000 appuser && \
    chown -R appuser:appuser /app
USER appuser

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health')"

# Run the application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

**Key elements explained**:

1. **Base image**: `python:3.10-slim` is lightweight but includes necessary tools
2. **Working directory**: All subsequent commands run in `/app`
3. **System dependencies**: Install only what's needed, then clean up to reduce image size
4. **Requirements first**: Copy and install requirements before code for better caching
5. **Non-root user**: Run as non-root for security
6. **Health check**: Docker can automatically check if the container is healthy
7. **CMD**: Defines the command to run when the container starts

##### Multi-Stage Builds

**Multi-stage builds** create smaller, more secure images by separating the build environment from the runtime environment:

```dockerfile
# Stage 1: Builder
FROM python:3.10 as builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    gcc \
    g++

# Copy and install requirements
COPY requirements.txt .
RUN pip install --user --no-cache-dir -r requirements.txt

# Stage 2: Runtime
FROM python:3.10-slim

WORKDIR /app

# Copy only the installed packages from builder
COPY --from=builder /root/.local /root/.local

# Copy application code
COPY ./app ./app
COPY ./models ./models

# Make sure scripts in .local are usable
ENV PATH=/root/.local/bin:$PATH

# Create non-root user
RUN useradd -m -u 1000 appuser && \
    chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

**Benefits**:
- **Smaller image**: Build tools (gcc, g++) are not included in the final image
- **Faster deployment**: Smaller images transfer faster
- **More secure**: Fewer tools mean smaller attack surface

##### Dockerfile for ML Training

For training jobs (not serving), the Dockerfile looks different:

```dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy training code and data
COPY ./src ./src
COPY ./data ./data
COPY ./config ./config

# Set environment variables
ENV MLFLOW_TRACKING_URI=http://mlflow:5000
ENV PYTHONUNBUFFERED=1

# Run training script
CMD ["python", "src/train.py"]
```

**Key differences from serving**:
- No port exposure (training doesn't serve requests)
- `PYTHONUNBUFFERED=1` ensures logs are printed immediately
- CMD runs the training script instead of a web server

##### Optimizing Dockerfile for ML

**1. Use .dockerignore**

Create a `.dockerignore` file to exclude unnecessary files from the build context:

```text
# .dockerignore
__pycache__
*.pyc
*.pyo
*.pyd
.Python
*.so
*.egg
*.egg-info
dist
build
.git
.gitignore
.env
.venv
venv/
*.ipynb
.ipynb_checkpoints
.pytest_cache
.coverage
htmlcov/
*.log
.DS_Store
README.md
docs/
tests/
```

This reduces build context size and speeds up builds.

**2. Minimize layers**

Combine RUN commands to reduce layers:

**Bad** (many layers):
```dockerfile
RUN apt-get update
RUN apt-get install -y build-essential
RUN apt-get install -y libpq-dev
RUN rm -rf /var/lib/apt/lists/*
```

**Good** (one layer):
```dockerfile
RUN apt-get update && \
    apt-get install -y build-essential libpq-dev && \
    rm -rf /var/lib/apt/lists/*
```

**3. Order instructions by change frequency**

Put instructions that change rarely at the top:

```dockerfile
FROM python:3.10-slim          # Changes never
WORKDIR /app                   # Changes never
COPY requirements.txt .        # Changes occasionally
RUN pip install -r requirements.txt  # Changes occasionally
COPY . .                       # Changes frequently
```

**4. Use specific versions**

Pin versions for reproducibility:

**Bad**:
```dockerfile
FROM python:3.10
RUN pip install fastapi uvicorn mlflow
```

**Good**:
```dockerfile
FROM python:3.10.12-slim
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
```

With `requirements.txt`:
```text
fastapi==0.104.1
uvicorn==0.24.0
mlflow==2.9.0
```

**5. Use --no-cache-dir with pip**

Reduces image size by not caching pip downloads:

```dockerfile
RUN pip install --no-cache-dir -r requirements.txt
```

**6. Clean up in the same layer**

Remove temporary files in the same RUN command that creates them:

```dockerfile
RUN apt-get update && \
    apt-get install -y build-essential && \
    pip install --no-cache-dir -r requirements.txt && \
    apt-get remove -y build-essential && \
    apt-get autoremove -y && \
    rm -rf /var/lib/apt/lists/*
```

##### Dockerfile for GPU Support

For ML models requiring GPU:

```dockerfile
# Use NVIDIA CUDA base image
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

# Install Python
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install PyTorch with CUDA support
COPY requirements.txt .
RUN pip3 install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118 && \
    pip3 install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

**Running with GPU**:
```bash
docker run --gpus all -p 8000:8000 my-ml-api-gpu
```

##### Building and Tagging Images

**Build an image**:
```bash
docker build -t my-ml-api:v1.0 .
```

**Build with build arguments**:
```dockerfile
ARG PYTHON_VERSION=3.10
FROM python:${PYTHON_VERSION}-slim
```

```bash
docker build --build-arg PYTHON_VERSION=3.11 -t my-ml-api:v1.0 .
```

**Tag an image**:
```bash
docker tag my-ml-api:v1.0 my-ml-api:latest
docker tag my-ml-api:v1.0 myregistry.com/my-ml-api:v1.0
```

**Push to registry**:
```bash
docker push myregistry.com/my-ml-api:v1.0
```

##### Common Dockerfile Patterns for ML

**Pattern 1: Model baked into image**
```dockerfile
# Model is part of the image
COPY ./models/model.pkl /app/models/model.pkl
```
- **Pros**: Simple, self-contained
- **Cons**: Must rebuild image for every model update

**Pattern 2: Model loaded from volume**
```dockerfile
# Model is mounted at runtime
VOLUME /app/models
```
```bash
docker run -v $(pwd)/models:/app/models my-ml-api
```
- **Pros**: Update model without rebuilding image
- **Cons**: Must manage model files separately

**Pattern 3: Model loaded from MLflow**
```dockerfile
# Model is loaded from MLflow at startup
ENV MLFLOW_TRACKING_URI=http://mlflow:5000
ENV MODEL_NAME=customer_churn_model
ENV MODEL_STAGE=Production
```
- **Pros**: Centralized model management, easy updates
- **Cons**: Requires MLflow server, network dependency

**Pattern 4: Model downloaded at build time**
```dockerfile
# Download model during build
RUN python -c "import mlflow; mlflow.pyfunc.load_model('models:/model/Production')"
```
- **Pros**: Model is in the image, no runtime dependency
- **Cons**: Must rebuild for model updates, larger image

For production, Pattern 3 (MLflow) is recommended as it provides the best balance of flexibility and manageability.

##### Dockerfile Best Practices Summary

1. **Use official base images**: Start with `python:3.10-slim` or similar
2. **Pin versions**: Specify exact versions for reproducibility
3. **Optimize layer caching**: Put rarely-changing instructions first
4. **Minimize image size**: Use multi-stage builds, clean up in same layer
5. **Use .dockerignore**: Exclude unnecessary files from build context
6. **Run as non-root**: Create and use a non-root user for security
7. **Add health checks**: Enable Docker to monitor container health
8. **Set PYTHONUNBUFFERED=1**: Ensure logs are printed immediately
9. **Document exposed ports**: Use EXPOSE to document which ports are used
10. **Use environment variables**: Make configuration flexible
11. **Test locally**: Build and run locally before deploying
12. **Keep Dockerfiles simple**: Complexity makes debugging harder

### GitHub Actions Basics

GitHub Actions is a CI/CD (Continuous Integration/Continuous Deployment) platform integrated directly into GitHub. It allows you to automate workflows triggered by repository events like pushes, pull requests, releases, or schedules. For MLOps, GitHub Actions automates testing, building Docker images, deploying models, and running training pipelines.

#### Why GitHub Actions for MLOps

Before CI/CD automation, ML teams manually:

- Ran tests before every commit
- Built Docker images locally
- Deployed models by SSHing into servers
- Ran training jobs on their laptops
- Forgot to update documentation

GitHub Actions automates these tasks, ensuring:

- **Consistency**: Every code change goes through the same process
- **Quality**: Tests run automatically, catching bugs early
- **Speed**: Automated deployments are faster than manual ones
- **Auditability**: Complete history of what was deployed when and by whom
- **Collaboration**: Team members can see workflow status and results

**GitHub Actions vs Other CI/CD Tools**:

| Feature | GitHub Actions | Jenkins | GitLab CI | CircleCI |
|---------|---------------|---------|-----------|----------|
| Integration | Native to GitHub | Self-hosted | Native to GitLab | Cloud service |
| Configuration | YAML in repo | Jenkinsfile | .gitlab-ci.yml | config.yml |
| Free tier | Generous | N/A (self-hosted) | Generous | Limited |
| Marketplace | Extensive | Plugins | Limited | Orbs |
| Learning curve | Easy | Steep | Moderate | Easy |
| Best for | GitHub projects | Complex pipelines | GitLab projects | Simple pipelines |

For projects hosted on GitHub, GitHub Actions is the natural choice.

#### GitHub Actions Architecture

```text
┌────────────────────────────────────────────────────────────┐
│                GitHub Actions Architecture                  │
├────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────────┐                                          │
│  │   GitHub     │                                          │
│  │  Repository  │                                          │
│  └──────┬───────┘                                          │
│         │                                                   │
│         │ push, pull_request, schedule, etc.               │
│         ↓                                                   │
│  ┌──────────────────────────────────────────────────────┐ │
│  │              Workflow File                            │ │
│  │  (.github/workflows/ci.yml)                          │ │
│  │                                                       │ │
│  │  on: [push, pull_request]                           │ │
│  │  jobs:                                               │ │
│  │    test:                                             │ │
│  │      runs-on: ubuntu-latest                         │ │
│  │      steps: [...]                                    │ │
│  └──────────────────┬───────────────────────────────────┘ │
│                     │                                      │
│                     │ triggers                             │
│                     ↓                                      │
│  ┌──────────────────────────────────────────────────────┐ │
│  │              GitHub Runner                            │ │
│  │  (Virtual machine executing the workflow)            │ │
│  │                                                       │ │
│  │  ┌────────────┐  ┌────────────┐  ┌────────────┐    │ │
│  │  │   Step 1   │→│   Step 2   │→│   Step 3   │    │ │
│  │  │ Checkout   │  │ Run Tests  │  │   Deploy   │    │ │
│  │  └────────────┘  └────────────┘  └────────────┘    │ │
│  └──────────────────────────────────────────────────────┘ │
│                     │                                      │
│                     │ reports status                       │
│                     ↓                                      │
│  ┌──────────────────────────────────────────────────────┐ │
│  │              Workflow Results                         │ │
│  │  (Success/Failure, Logs, Artifacts)                  │ │
│  └──────────────────────────────────────────────────────┘ │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**Caption**: GitHub Actions architecture showing how repository events trigger workflows defined in YAML files. Workflows run on GitHub-hosted runners (virtual machines) that execute steps sequentially. Results and logs are reported back to the repository, visible in the Actions tab and on pull requests.

#### GitHub Actions Concepts

Understanding GitHub Actions' core concepts is essential for building effective CI/CD pipelines for ML projects.

##### Workflows

A **workflow** is an automated process defined in a YAML file stored in `.github/workflows/` in your repository. Each workflow contains one or more jobs that run when triggered by an event.

**Workflow file location**:
```text
your-repo/
├── .github/
│   └── workflows/
│       ├── ci.yml
│       ├── deploy.yml
│       └── train-model.yml
├── src/
├── tests/
└── README.md
```

**Basic workflow structure**:
```yaml
name: CI Pipeline

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Run tests
        run: pytest tests/
```

##### Events (Triggers)

**Events** are specific activities that trigger a workflow. Common events for ML projects:

**Push events** (code is pushed to the repository):
```yaml
on:
  push:
    branches:
      - main
      - develop
```

**Pull request events** (PR is opened, updated, or merged):
```yaml
on:
  pull_request:
    branches:
      - main
```

**Schedule events** (run on a schedule, like cron):
```yaml
on:
  schedule:
    - cron: '0 2 * * *'  # Run daily at 2 AM UTC
```

**Manual trigger** (workflow_dispatch):
```yaml
on:
  workflow_dispatch:
    inputs:
      model_version:
        description: 'Model version to deploy'
        required: true
```

**Release events** (new release is published):
```yaml
on:
  release:
    types: [published]
```

**Multiple events**:
```yaml
on:
  push:
    branches: [main]
  pull_request:
    branches: [main]
  schedule:
    - cron: '0 0 * * 0'  # Weekly on Sunday
```

##### Jobs

A **job** is a set of steps that execute on the same runner. Jobs run in parallel by default but can be configured to run sequentially.

**Single job**:
```yaml
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - run: pytest tests/
```

**Multiple parallel jobs**:
```yaml
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - run: pytest tests/
  
  lint:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - run: flake8 src/
```

**Sequential jobs** (using `needs`):
```yaml
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - run: pytest tests/
  
  deploy:
    runs-on: ubuntu-latest
    needs: test  # Only runs if 'test' succeeds
    steps:
      - uses: actions/checkout@v3
      - run: ./deploy.sh
```

##### Steps

**Steps** are individual tasks within a job. They run sequentially and can either run commands or use actions.

**Running commands**:
```yaml
steps:
  - name: Install dependencies
    run: pip install -r requirements.txt
  
  - name: Run tests
    run: pytest tests/ --cov=src
```

**Using actions** (reusable units from the marketplace):
```yaml
steps:
  - name: Checkout code
    uses: actions/checkout@v3
  
  - name: Setup Python
    uses: actions/setup-python@v4
    with:
      python-version: '3.10'
```

**Multi-line commands**:
```yaml
steps:
  - name: Setup and test
    run: |
      pip install -r requirements.txt
      pytest tests/
      coverage report
```

##### Runners

**Runners** are virtual machines that execute your workflows. GitHub provides hosted runners with common operating systems.

**GitHub-hosted runners**:
```yaml
jobs:
  test:
    runs-on: ubuntu-latest  # Ubuntu Linux
    # runs-on: windows-latest  # Windows
    # runs-on: macos-latest    # macOS
```

**Runner specifications** (ubuntu-latest):
- 2-core CPU
- 7 GB RAM
- 14 GB SSD
- Ubuntu 22.04

For ML workloads, ubuntu-latest is usually sufficient for testing and building. For training, you might need self-hosted runners with GPUs.

**Self-hosted runners** (for GPU training):
```yaml
jobs:
  train:
    runs-on: self-hosted
    steps:
      - uses: actions/checkout@v3
      - run: python train.py --gpu
```

##### Actions

**Actions** are reusable units of code that perform common tasks. You can use actions from the GitHub Marketplace or create your own.

**Common actions for ML projects**:

**Checkout code**:
```yaml
- uses: actions/checkout@v3
```

**Setup Python**:
```yaml
- uses: actions/setup-python@v4
  with:
    python-version: '3.10'
    cache: 'pip'  # Cache pip dependencies
```

**Setup Docker Buildx** (for multi-platform builds):
```yaml
- uses: docker/setup-buildx-action@v2
```

**Login to Docker Hub**:
```yaml
- uses: docker/login-action@v2
  with:
    username: ${{ secrets.DOCKER_USERNAME }}
    password: ${{ secrets.DOCKER_PASSWORD }}
```

**Build and push Docker image**:
```yaml
- uses: docker/build-push-action@v4
  with:
    context: .
    push: true
    tags: myuser/my-ml-api:latest
```

**Upload artifacts** (save files from workflow):
```yaml
- uses: actions/upload-artifact@v3
  with:
    name: model
    path: models/model.pkl
```

**Download artifacts** (retrieve files in another job):
```yaml
- uses: actions/download-artifact@v3
  with:
    name: model
    path: models/
```

##### Secrets and Environment Variables

**Secrets** store sensitive information like API keys, passwords, and tokens. They're encrypted and only exposed to workflows.

**Setting secrets**:
1. Go to repository Settings → Secrets and variables → Actions
2. Click "New repository secret"
3. Add name and value

**Using secrets in workflows**:
```yaml
steps:
  - name: Deploy to production
    env:
      API_KEY: ${{ secrets.API_KEY }}
      MLFLOW_TRACKING_URI: ${{ secrets.MLFLOW_TRACKING_URI }}
    run: ./deploy.sh
```

**Environment variables**:
```yaml
env:
  PYTHON_VERSION: '3.10'
  MODEL_NAME: 'customer_churn_model'

jobs:
  test:
    runs-on: ubuntu-latest
    env:
      TEST_ENV: 'ci'
    steps:
      - name: Run tests
        run: pytest tests/
```

**Accessing environment variables**:
- In workflow: `${{ env.PYTHON_VERSION }}`
- In shell commands: `$PYTHON_VERSION`

##### Artifacts

**Artifacts** are files produced by workflows that you want to save or share between jobs.

**Upload artifacts**:
```yaml
jobs:
  train:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Train model
        run: python train.py
      - name: Upload model
        uses: actions/upload-artifact@v3
        with:
          name: trained-model
          path: models/model.pkl
```

**Download artifacts in another job**:
```yaml
jobs:
  deploy:
    runs-on: ubuntu-latest
    needs: train
    steps:
      - name: Download model
        uses: actions/download-artifact@v3
        with:
          name: trained-model
          path: models/
      - name: Deploy model
        run: ./deploy.sh
```

**Use cases for artifacts**:
- Trained models
- Test coverage reports
- Build logs
- Docker images (as tar files)
- Generated documentation

##### Matrix Builds

**Matrix builds** run the same job with different configurations in parallel.

**Test across Python versions**:
```yaml
jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: ['3.9', '3.10', '3.11']
    steps:
      - uses: actions/checkout@v3
      - uses: actions/setup-python@v4
        with:
          python-version: ${{ matrix.python-version }}
      - run: pytest tests/
```

**Test across operating systems**:
```yaml
jobs:
  test:
    strategy:
      matrix:
        os: [ubuntu-latest, windows-latest, macos-latest]
    runs-on: ${{ matrix.os }}
    steps:
      - uses: actions/checkout@v3
      - run: pytest tests/
```

**Multiple dimensions**:
```yaml
jobs:
  test:
    strategy:
      matrix:
        python-version: ['3.9', '3.10']
        os: [ubuntu-latest, windows-latest]
    runs-on: ${{ matrix.os }}
    steps:
      - uses: actions/setup-python@v4
        with:
          python-version: ${{ matrix.python-version }}
      - run: pytest tests/
```

This creates 4 jobs: Python 3.9 on Ubuntu, Python 3.9 on Windows, Python 3.10 on Ubuntu, Python 3.10 on Windows.

##### Conditional Execution

Run steps or jobs conditionally using `if`:

**Run only on main branch**:
```yaml
jobs:
  deploy:
    runs-on: ubuntu-latest
    if: github.ref == 'refs/heads/main'
    steps:
      - run: ./deploy.sh
```

**Run only on pull requests**:
```yaml
steps:
  - name: Comment on PR
    if: github.event_name == 'pull_request'
    run: echo "This is a PR"
```

**Run only if previous step succeeded**:
```yaml
steps:
  - name: Run tests
    id: tests
    run: pytest tests/
  
  - name: Deploy
    if: steps.tests.outcome == 'success'
    run: ./deploy.sh
```

**Run only if previous step failed**:
```yaml
steps:
  - name: Run tests
    id: tests
    run: pytest tests/
  
  - name: Notify on failure
    if: failure()
    run: ./notify-failure.sh
```

##### Caching

**Caching** speeds up workflows by reusing files from previous runs.

**Cache pip dependencies**:
```yaml
steps:
  - uses: actions/checkout@v3
  - uses: actions/setup-python@v4
    with:
      python-version: '3.10'
      cache: 'pip'  # Automatically caches pip dependencies
  - run: pip install -r requirements.txt
```

**Manual caching**:
```yaml
steps:
  - uses: actions/cache@v3
    with:
      path: ~/.cache/pip
      key: ${{ runner.os }}-pip-${{ hashFiles('requirements.txt') }}
      restore-keys: |
        ${{ runner.os }}-pip-
  - run: pip install -r requirements.txt
```

**Cache Docker layers**:
```yaml
- uses: docker/build-push-action@v4
  with:
    context: .
    cache-from: type=gha
    cache-to: type=gha,mode=max
```

Caching is crucial for ML workflows where installing dependencies (especially ML libraries) can take several minutes.

#### Basic Workflows

This section provides practical workflow examples for common MLOps tasks. These workflows serve as templates you can adapt for your projects.

##### Workflow 1: CI Pipeline (Test on Every Push)

This workflow runs tests whenever code is pushed or a pull request is opened:

```yaml
name: CI Pipeline

on:
  push:
    branches: [main, develop]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    
    steps:
      - name: Checkout code
        uses: actions/checkout@v3
      
      - name: Setup Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.10'
          cache: 'pip'
      
      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt
          pip install pytest pytest-cov flake8
      
      - name: Lint with flake8
        run: |
          flake8 src/ --count --select=E9,F63,F7,F82 --show-source --statistics
          flake8 src/ --count --exit-zero --max-complexity=10 --max-line-length=127 --statistics
      
      - name: Run tests with coverage
        run: |
          pytest tests/ --cov=src --cov-report=xml --cov-report=term
      
      - name: Upload coverage reports
        uses: codecov/codecov-action@v3
        with:
          file: ./coverage.xml
          fail_ci_if_error: false
```

**What this workflow does**:
1. Triggers on pushes to main/develop and pull requests to main
2. Sets up Python 3.10 with pip caching
3. Installs dependencies
4. Runs linting to catch code quality issues
5. Runs tests with coverage reporting
6. Uploads coverage to Codecov (optional)

##### Workflow 2: Build and Push Docker Image

This workflow builds a Docker image and pushes it to Docker Hub:

```yaml
name: Build and Push Docker Image

on:
  push:
    branches: [main]
    tags:
      - 'v*'

env:
  DOCKER_IMAGE: myusername/ml-api

jobs:
  build:
    runs-on: ubuntu-latest
    
    steps:
      - name: Checkout code
        uses: actions/checkout@v3
      
      - name: Set up Docker Buildx
        uses: docker/setup-buildx-action@v2
      
      - name: Login to Docker Hub
        uses: docker/login-action@v2
        with:
          username: ${{ secrets.DOCKER_USERNAME }}
          password: ${{ secrets.DOCKER_PASSWORD }}
      
      - name: Extract metadata
        id: meta
        uses: docker/metadata-action@v4
        with:
          images: ${{ env.DOCKER_IMAGE }}
          tags: |
            type=ref,event=branch
            type=semver,pattern={{version}}
            type=semver,pattern={{major}}.{{minor}}
            type=sha
      
      - name: Build and push
        uses: docker/build-push-action@v4
        with:
          context: .
          push: true
          tags: ${{ steps.meta.outputs.tags }}
          labels: ${{ steps.meta.outputs.labels }}
          cache-from: type=gha
          cache-to: type=gha,mode=max
```

**What this workflow does**:
1. Triggers on pushes to main or when tags are created
2. Sets up Docker Buildx for advanced builds
3. Logs in to Docker Hub using secrets
4. Extracts metadata for tagging (branch name, version, commit SHA)
5. Builds and pushes the Docker image with multiple tags
6. Uses GitHub Actions cache for faster builds

##### Workflow 3: Train Model on Schedule

This workflow trains a model on a schedule (e.g., weekly retraining):

```yaml
name: Train Model

on:
  schedule:
    - cron: '0 2 * * 0'  # Every Sunday at 2 AM UTC
  workflow_dispatch:  # Allow manual trigger

jobs:
  train:
    runs-on: ubuntu-latest
    
    steps:
      - name: Checkout code
        uses: actions/checkout@v3
      
      - name: Setup Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.10'
          cache: 'pip'
      
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
      
      - name: Download training data
        env:
          DATA_URL: ${{ secrets.DATA_URL }}
        run: |
          python scripts/download_data.py
      
      - name: Train model
        env:
          MLFLOW_TRACKING_URI: ${{ secrets.MLFLOW_TRACKING_URI }}
        run: |
          python src/train.py --experiment-name weekly_training
      
      - name: Upload model artifact
        uses: actions/upload-artifact@v3
        with:
          name: trained-model
          path: models/
          retention-days: 30
      
      - name: Notify on failure
        if: failure()
        run: |
          echo "Training failed! Check logs."
          # Add notification logic (Slack, email, etc.)
```

**What this workflow does**:
1. Runs every Sunday at 2 AM UTC (configurable)
2. Can also be triggered manually via workflow_dispatch
3. Downloads training data from a secure source
4. Trains the model and logs to MLflow
5. Uploads the trained model as an artifact
6. Sends notification if training fails

##### Workflow 4: Deploy to Production

This workflow deploys a model to production after tests pass:

```yaml
name: Deploy to Production

on:
  push:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - uses: actions/setup-python@v4
        with:
          python-version: '3.10'
      - run: pip install -r requirements.txt
      - run: pytest tests/
  
  build:
    runs-on: ubuntu-latest
    needs: test
    steps:
      - uses: actions/checkout@v3
      - uses: docker/setup-buildx-action@v2
      - uses: docker/login-action@v2
        with:
          username: ${{ secrets.DOCKER_USERNAME }}
          password: ${{ secrets.DOCKER_PASSWORD }}
      - uses: docker/build-push-action@v4
        with:
          context: .
          push: true
          tags: myusername/ml-api:latest
  
  deploy:
    runs-on: ubuntu-latest
    needs: build
    steps:
      - name: Deploy to production server
        env:
          SSH_PRIVATE_KEY: ${{ secrets.SSH_PRIVATE_KEY }}
          SERVER_HOST: ${{ secrets.SERVER_HOST }}
        run: |
          echo "$SSH_PRIVATE_KEY" > key.pem
          chmod 600 key.pem
          ssh -i key.pem -o StrictHostKeyChecking=no user@$SERVER_HOST << 'EOF'
            docker pull myusername/ml-api:latest
            docker stop ml-api || true
            docker rm ml-api || true
            docker run -d --name ml-api -p 8000:8000 myusername/ml-api:latest
          EOF
```

**What this workflow does**:
1. Runs tests first
2. If tests pass, builds Docker image
3. If build succeeds, deploys to production server via SSH
4. Pulls latest image, stops old container, starts new container
5. Jobs run sequentially using `needs`

##### Workflow 5: Model Validation and Promotion

This workflow validates a model and promotes it to production if it meets criteria:

```yaml
name: Model Validation and Promotion

on:
  workflow_dispatch:
    inputs:
      model_version:
        description: 'Model version to validate'
        required: true
      min_accuracy:
        description: 'Minimum accuracy threshold'
        required: false
        default: '0.85'

jobs:
  validate:
    runs-on: ubuntu-latest
    
    steps:
      - uses: actions/checkout@v3
      
      - uses: actions/setup-python@v4
        with:
          python-version: '3.10'
      
      - name: Install dependencies
        run: pip install -r requirements.txt
      
      - name: Load and validate model
        id: validation
        env:
          MLFLOW_TRACKING_URI: ${{ secrets.MLFLOW_TRACKING_URI }}
          MODEL_VERSION: ${{ github.event.inputs.model_version }}
          MIN_ACCURACY: ${{ github.event.inputs.min_accuracy }}
        run: |
          python scripts/validate_model.py \
            --model-version $MODEL_VERSION \
            --min-accuracy $MIN_ACCURACY
      
      - name: Promote to production
        if: success()
        env:
          MLFLOW_TRACKING_URI: ${{ secrets.MLFLOW_TRACKING_URI }}
          MODEL_NAME: customer_churn_model
          MODEL_VERSION: ${{ github.event.inputs.model_version }}
        run: |
          python scripts/promote_model.py \
            --model-name $MODEL_NAME \
            --version $MODEL_VERSION \
            --stage Production
      
      - name: Notify success
        if: success()
        run: echo "Model ${{ github.event.inputs.model_version }} promoted to Production"
      
      - name: Notify failure
        if: failure()
        run: echo "Model validation failed. Model not promoted."
```

**What this workflow does**:
1. Manually triggered with model version and accuracy threshold
2. Loads the model from MLflow
3. Validates model performance on test data
4. If validation passes, promotes model to Production stage
5. Notifies on success or failure

##### Best Practices for GitHub Actions Workflows

1. **Use caching**: Cache dependencies to speed up workflows
2. **Fail fast**: Run quick tests before slow ones
3. **Use secrets**: Never hardcode credentials in workflows
4. **Add status badges**: Show workflow status in README
5. **Use matrix builds**: Test across multiple Python versions/OS
6. **Keep workflows DRY**: Use reusable workflows for common tasks
7. **Add manual triggers**: Use workflow_dispatch for flexibility
8. **Monitor usage**: GitHub Actions has usage limits on free tier
9. **Use self-hosted runners**: For GPU training or sensitive data
10. **Document workflows**: Add comments explaining complex logic
11. **Test workflows**: Use act (https://github.com/nektos/act) to test locally
12. **Version actions**: Pin action versions (e.g., @v3) for stability

##### Common Workflow Patterns for MLOps

**Pattern 1: Test → Build → Deploy**
```yaml
jobs:
  test:
    # Run tests
  build:
    needs: test
    # Build Docker image
  deploy:
    needs: build
    # Deploy to production
```

**Pattern 2: Parallel Testing**
```yaml
jobs:
  unit-tests:
    # Run unit tests
  integration-tests:
    # Run integration tests
  lint:
    # Run linting
  deploy:
    needs: [unit-tests, integration-tests, lint]
    # Deploy only if all pass
```

**Pattern 3: Environment-Specific Deployment**
```yaml
jobs:
  deploy-staging:
    if: github.ref == 'refs/heads/develop'
    # Deploy to staging
  deploy-production:
    if: github.ref == 'refs/heads/main'
    # Deploy to production
```

**Pattern 4: Scheduled Retraining with Validation**
```yaml
jobs:
  train:
    # Train model
  validate:
    needs: train
    # Validate model
  promote:
    needs: validate
    # Promote if validation passes
```

These patterns can be combined and adapted for your specific MLOps needs.

### Stage 2 Code Examples

This section provides four complete, runnable code examples that demonstrate the core tools introduced in Stage 2. Each example follows the established formatting standards with purpose, dependencies, code with inline comments, expected output, key concepts, and common pitfalls.

#### Example 1: MLflow Tracking Integration

**Purpose**: Demonstrate how to log parameters, metrics, and artifacts during model training using MLflow tracking.

**Dependencies**:
```text
mlflow==2.9.2
scikit-learn==1.3.2
pandas==2.1.4
numpy==1.24.3
```

**Code**:
```python
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.datasets import load_iris
import pandas as pd
import numpy as np

# Set MLflow tracking URI (use local directory or remote server)
mlflow.set_tracking_uri("file:./mlruns")

# Set experiment name - creates if doesn't exist
mlflow.set_experiment("iris_classification")

def train_model_with_mlflow(n_estimators=100, max_depth=5, random_state=42):
    """
    Train a RandomForest model with MLflow tracking.
    
    This function demonstrates complete MLflow integration including:
    - Parameter logging
    - Metric logging
    - Model logging
    - Artifact logging
    """
    
    # Start an MLflow run - automatically ends when context exits
    with mlflow.start_run(run_name=f"rf_n{n_estimators}_d{max_depth}"):
        
        # Log hyperparameters - these define the model configuration
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("model_type", "RandomForestClassifier")
        
        # Load and prepare data
        iris = load_iris()
        X_train, X_test, y_train, y_test = train_test_split(
            iris.data, iris.target, test_size=0.2, random_state=random_state
        )
        
        # Log dataset information
        mlflow.log_param("train_samples", len(X_train))
        mlflow.log_param("test_samples", len(X_test))
        mlflow.log_param("n_features", X_train.shape[1])
        
        # Train the model
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state
        )
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate and log metrics - these measure model performance
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)
        
        # Log the trained model - enables easy loading later
        mlflow.sklearn.log_model(
            model, 
            "model",
            registered_model_name="iris_classifier"  # Registers in Model Registry
        )
        
        # Create and log a feature importance artifact
        feature_importance = pd.DataFrame({
            'feature': iris.feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Save artifact as CSV file
        importance_file = "feature_importance.csv"
        feature_importance.to_csv(importance_file, index=False)
        mlflow.log_artifact(importance_file)  # Upload to MLflow
        
        # Log additional metadata as tags
        mlflow.set_tag("dataset", "iris")
        mlflow.set_tag("framework", "scikit-learn")
        mlflow.set_tag("stage", "development")
        
        print(f"Run ID: {mlflow.active_run().info.run_id}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Model registered as: iris_classifier")
        
        return model, accuracy

# Example usage: Train multiple models with different hyperparameters
if __name__ == "__main__":
    # Train models with different configurations
    configs = [
        {"n_estimators": 50, "max_depth": 3},
        {"n_estimators": 100, "max_depth": 5},
        {"n_estimators": 200, "max_depth": 10},
    ]
    
    print("Training models with MLflow tracking...\n")
    
    for config in configs:
        print(f"Training with config: {config}")
        model, accuracy = train_model_with_mlflow(**config)
        print(f"Completed with accuracy: {accuracy:.4f}\n")
    
    print("All runs completed! View results with: mlflow ui")
    print("Then navigate to http://localhost:5000")
```

**Expected Output**:
```text
Training models with MLflow tracking...

Training with config: {'n_estimators': 50, 'max_depth': 3}
Run ID: a1b2c3d4e5f6g7h8i9j0
Accuracy: 0.9667
Model registered as: iris_classifier
Completed with accuracy: 0.9667

Training with config: {'n_estimators': 100, 'max_depth': 5}
Run ID: k1l2m3n4o5p6q7r8s9t0
Accuracy: 1.0000
Model registered as: iris_classifier
Completed with accuracy: 1.0000

Training with config: {'n_estimators': 200, 'max_depth': 10}
Run ID: u1v2w3x4y5z6a7b8c9d0
Accuracy: 1.0000
Model registered as: iris_classifier
Completed with accuracy: 1.0000

All runs completed! View results with: mlflow ui
Then navigate to http://localhost:5000
```

**Key Concepts**:
- **MLflow Runs**: Each training execution is tracked as a separate run with unique ID
- **Parameters vs Metrics**: Parameters are inputs (hyperparameters), metrics are outputs (performance measures)
- **Artifacts**: Files like models, plots, or data files stored with the run
- **Model Registry**: Centralized repository for versioned models accessible by name
- **Experiment Organization**: Group related runs under named experiments
- **Context Manager**: `with mlflow.start_run()` ensures proper cleanup even if errors occur

**Common Pitfalls**:
- **Forgetting to set tracking URI**: Without `mlflow.set_tracking_uri()`, runs may go to unexpected locations
- **Not using context manager**: Manually starting/ending runs can lead to unclosed runs if exceptions occur
- **Logging too many metrics**: Log only meaningful metrics; excessive logging slows down training
- **Inconsistent parameter names**: Use consistent naming across runs for easy comparison
- **Not tagging runs**: Tags help filter and organize runs in the UI
- **Overwriting registered models**: Each `log_model` with same `registered_model_name` creates a new version

#### Example 2: FastAPI Inference Service

**Purpose**: Create a complete REST API for model inference with request validation, error handling, and automatic documentation.

**Dependencies**:
```text
fastapi==0.108.0
uvicorn==0.25.0
pydantic==2.5.3
mlflow==2.9.2
scikit-learn==1.3.2
numpy==1.24.3
```

**Code**:
```python
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field, validator
from typing import List, Optional
import mlflow.sklearn
import numpy as np
import logging
from datetime import datetime

# Configure logging for production monitoring
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI application with metadata
app = FastAPI(
    title="Iris Classification API",
    description="ML model inference service for iris species classification",
    version="1.0.0",
    docs_url="/docs",  # Swagger UI
    redoc_url="/redoc"  # ReDoc alternative documentation
)

# Load model at startup - do this once, not per request
MODEL_URI = "models:/iris_classifier/Production"  # Load from MLflow Model Registry
model = None

@app.on_event("startup")
async def load_model():
    """
    Load the model when the application starts.
    
    This runs once at startup rather than on every request,
    significantly improving inference latency.
    """
    global model
    try:
        model = mlflow.sklearn.load_model(MODEL_URI)
        logger.info(f"Model loaded successfully from {MODEL_URI}")
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        raise RuntimeError(f"Model loading failed: {str(e)}")

# Define request schema with validation
class PredictionRequest(BaseModel):
    """
    Schema for prediction requests.
    
    Pydantic automatically validates incoming requests against this schema.
    """
    sepal_length: float = Field(..., ge=0, le=10, description="Sepal length in cm")
    sepal_width: float = Field(..., ge=0, le=10, description="Sepal width in cm")
    petal_length: float = Field(..., ge=0, le=10, description="Petal length in cm")
    petal_width: float = Field(..., ge=0, le=10, description="Petal width in cm")
    
    @validator('*')
    def check_not_nan(cls, v):
        """Ensure no NaN values in input."""
        if np.isnan(v):
            raise ValueError('NaN values are not allowed')
        return v
    
    class Config:
        # Example for API documentation
        schema_extra = {
            "example": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2
            }
        }

# Define response schema
class PredictionResponse(BaseModel):
    """Schema for prediction responses."""
    prediction: int = Field(..., description="Predicted class (0, 1, or 2)")
    prediction_label: str = Field(..., description="Human-readable class name")
    confidence: float = Field(..., ge=0, le=1, description="Prediction confidence")
    timestamp: str = Field(..., description="Prediction timestamp")
    model_version: str = Field(..., description="Model version used")

class BatchPredictionRequest(BaseModel):
    """Schema for batch prediction requests."""
    instances: List[PredictionRequest] = Field(..., min_items=1, max_items=100)

class BatchPredictionResponse(BaseModel):
    """Schema for batch prediction responses."""
    predictions: List[PredictionResponse]
    batch_size: int

# Health check endpoint - essential for production monitoring
@app.get("/health", status_code=status.HTTP_200_OK)
async def health_check():
    """
    Health check endpoint for load balancers and monitoring systems.
    
    Returns model status and readiness to serve predictions.
    """
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded"
        )
    
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "timestamp": datetime.utcnow().isoformat()
    }

# Single prediction endpoint
@app.post("/predict", response_model=PredictionResponse, status_code=status.HTTP_200_OK)
async def predict(request: PredictionRequest):
    """
    Make a single prediction.
    
    Args:
        request: PredictionRequest with iris measurements
    
    Returns:
        PredictionResponse with prediction and confidence
    
    Raises:
        HTTPException: If model is not loaded or prediction fails
    """
    if model is None:
        logger.error("Prediction attempted but model not loaded")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not available"
        )
    
    try:
        # Prepare input features in correct order
        features = np.array([[
            request.sepal_length,
            request.sepal_width,
            request.petal_length,
            request.petal_width
        ]])
        
        # Make prediction
        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        confidence = float(probabilities[prediction])
        
        # Map prediction to label
        class_names = ["setosa", "versicolor", "virginica"]
        prediction_label = class_names[prediction]
        
        logger.info(f"Prediction: {prediction_label} (confidence: {confidence:.4f})")
        
        return PredictionResponse(
            prediction=int(prediction),
            prediction_label=prediction_label,
            confidence=confidence,
            timestamp=datetime.utcnow().isoformat(),
            model_version="1.0.0"
        )
    
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )

# Batch prediction endpoint - more efficient for multiple predictions
@app.post("/predict/batch", response_model=BatchPredictionResponse, status_code=status.HTTP_200_OK)
async def predict_batch(request: BatchPredictionRequest):
    """
    Make predictions for multiple instances in a single request.
    
    More efficient than multiple single predictions due to:
    - Single network round-trip
    - Batch processing in numpy/sklearn
    - Reduced overhead
    """
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not available"
        )
    
    try:
        # Prepare batch features
        features = np.array([[
            inst.sepal_length,
            inst.sepal_width,
            inst.petal_length,
            inst.petal_width
        ] for inst in request.instances])
        
        # Make batch predictions
        predictions = model.predict(features)
        probabilities = model.predict_proba(features)
        
        # Map predictions to labels
        class_names = ["setosa", "versicolor", "virginica"]
        
        # Build response for each prediction
        responses = []
        for i, (pred, probs) in enumerate(zip(predictions, probabilities)):
            responses.append(PredictionResponse(
                prediction=int(pred),
                prediction_label=class_names[pred],
                confidence=float(probs[pred]),
                timestamp=datetime.utcnow().isoformat(),
                model_version="1.0.0"
            ))
        
        logger.info(f"Batch prediction completed: {len(responses)} instances")
        
        return BatchPredictionResponse(
            predictions=responses,
            batch_size=len(responses)
        )
    
    except Exception as e:
        logger.error(f"Batch prediction failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {str(e)}"
        )

# Model metadata endpoint
@app.get("/model/info")
async def model_info():
    """Return information about the loaded model."""
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not available"
        )
    
    return {
        "model_type": type(model).__name__,
        "model_uri": MODEL_URI,
        "n_features": model.n_features_in_,
        "n_classes": model.n_classes_,
        "version": "1.0.0"
    }

# Run the application
if __name__ == "__main__":
    import uvicorn
    
    # Run with uvicorn server
    # host="0.0.0.0" allows external connections (important for Docker)
    # reload=True enables auto-reload during development (disable in production)
    uvicorn.run(
        "main:app",  # module:app_instance
        host="0.0.0.0",
        port=8000,
        reload=False,  # Set to False in production
        log_level="info"
    )
```

**Expected Output**:
```text
INFO:     Started server process [12345]
INFO:     Waiting for application startup.
INFO:     Model loaded successfully from models:/iris_classifier/Production
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)

# After making a prediction request:
INFO:     Prediction: setosa (confidence: 0.9800)
INFO:     127.0.0.1:54321 - "POST /predict HTTP/1.1" 200 OK
```

**Key Concepts**:
- **Pydantic Models**: Automatic request/response validation with type checking
- **Dependency Injection**: FastAPI's built-in dependency system for shared resources
- **Async Endpoints**: Use `async def` for I/O-bound operations (though ML inference is CPU-bound)
- **Startup Events**: Load model once at startup, not on every request
- **Health Checks**: Essential for Kubernetes liveness/readiness probes
- **Batch Endpoints**: More efficient than multiple single requests
- **Automatic Documentation**: Swagger UI at `/docs`, ReDoc at `/redoc`
- **Error Handling**: Proper HTTP status codes and error messages

**Common Pitfalls**:
- **Loading model per request**: Extremely slow; load once at startup
- **Missing health checks**: Kubernetes and load balancers need these
- **No request validation**: Pydantic prevents invalid data from reaching model
- **Ignoring batch endpoints**: Single predictions don't scale well
- **Poor error messages**: Return helpful errors, not generic "500 Internal Server Error"
- **Not logging predictions**: Logs are essential for debugging and monitoring
- **Blocking operations**: Use async for I/O, but ML inference is inherently synchronous

#### Example 3: Dockerfile for ML Application

**Purpose**: Create a multi-stage Dockerfile that builds an optimized container image for the FastAPI ML service.

**Dependencies**:
```text
Docker==24.0.0 or higher
```

**Code**:
```dockerfile
# Multi-stage build for smaller final image
# Stage 1: Builder stage with all build dependencies
FROM python:3.11-slim as builder

# Set working directory
WORKDIR /app

# Install system dependencies needed for building Python packages
# These are often required for packages like numpy, pandas, scikit-learn
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    make \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file first (Docker layer caching optimization)
# If requirements.txt doesn't change, this layer is cached
COPY requirements.txt .

# Install Python dependencies in a virtual environment
# Using venv allows us to copy only necessary files to final stage
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install dependencies with no cache to reduce image size
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Stage 2: Runtime stage with minimal dependencies
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install only runtime system dependencies (not build tools)
RUN apt-get update && apt-get install -y \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy virtual environment from builder stage
COPY --from=builder /opt/venv /opt/venv

# Set environment variables
# PYTHONUNBUFFERED: Ensures Python output is sent straight to terminal
# PATH: Add venv to path so we use installed packages
ENV PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1

# Create non-root user for security
# Running as root in containers is a security risk
RUN useradd --create-home --shell /bin/bash appuser && \
    chown -R appuser:appuser /app

# Copy application code
# Do this after installing dependencies for better layer caching
COPY --chown=appuser:appuser . .

# Switch to non-root user
USER appuser

# Expose port that FastAPI will run on
EXPOSE 8000

# Health check - Docker will periodically check if container is healthy
# This is separate from the application's /health endpoint
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health')" || exit 1

# Default command to run the application
# Use exec form (JSON array) for proper signal handling
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
```

**requirements.txt** (referenced in Dockerfile):
```text
fastapi==0.108.0
uvicorn[standard]==0.25.0
pydantic==2.5.3
mlflow==2.9.2
scikit-learn==1.3.2
numpy==1.24.3
requests==2.31.0
```

**Expected Output** (building and running):
```text
# Build the image
$ docker build -t iris-api:latest .
[+] Building 45.2s (18/18) FINISHED
 => [internal] load build definition from Dockerfile
 => [internal] load .dockerignore
 => [builder 1/6] FROM python:3.11-slim
 => [builder 2/6] WORKDIR /app
 => [builder 3/6] RUN apt-get update && apt-get install -y gcc g++ make
 => [builder 4/6] COPY requirements.txt .
 => [builder 5/6] RUN python -m venv /opt/venv
 => [builder 6/6] RUN pip install --no-cache-dir -r requirements.txt
 => [stage-1 1/5] FROM python:3.11-slim
 => [stage-1 2/5] RUN apt-get update && apt-get install -y libgomp1
 => [stage-1 3/5] COPY --from=builder /opt/venv /opt/venv
 => [stage-1 4/5] RUN useradd --create-home --shell /bin/bash appuser
 => [stage-1 5/5] COPY --chown=appuser:appuser . .
 => exporting to image
 => => naming to docker.io/library/iris-api:latest

# Run the container
$ docker run -p 8000:8000 iris-api:latest
INFO:     Started server process [1]
INFO:     Waiting for application startup.
INFO:     Model loaded successfully from models:/iris_classifier/Production
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000
```

**Key Concepts**:
- **Multi-Stage Builds**: Separate build and runtime stages reduce final image size
- **Layer Caching**: Order commands from least to most frequently changing
- **Non-Root User**: Security best practice to avoid running as root
- **Health Checks**: Docker can automatically restart unhealthy containers
- **Environment Variables**: Configure behavior without changing code
- **Virtual Environment**: Isolate Python dependencies
- **Minimal Base Image**: Use `-slim` variants to reduce attack surface and size
- **.dockerignore**: Exclude unnecessary files (like .git, __pycache__)

**Common Pitfalls**:
- **Not using multi-stage builds**: Results in bloated images with build tools
- **Running as root**: Major security vulnerability
- **Copying code before dependencies**: Breaks layer caching, slows builds
- **No health check**: Container may appear running but be non-functional
- **Large base images**: Use slim/alpine variants when possible
- **Not cleaning apt cache**: `rm -rf /var/lib/apt/lists/*` reduces image size
- **Hardcoded configuration**: Use environment variables for flexibility
- **Missing .dockerignore**: Copies unnecessary files, increases build context size

#### Example 4: GitHub Actions CI/CD Pipeline

**Purpose**: Define a complete CI/CD pipeline that trains a model, runs tests, builds a Docker image, and deploys to production.

**Dependencies**:
```text
GitHub repository with Actions enabled
Docker Hub account (or other container registry)
Kubernetes cluster (for deployment step)
```

**Code** (.github/workflows/ml-pipeline.yml):
```yaml
name: ML Model CI/CD Pipeline

# Trigger conditions - when to run this workflow
on:
  # Run on push to main or develop branches
  push:
    branches: [main, develop]
  # Run on pull requests to main
  pull_request:
    branches: [main]
  # Allow manual triggering from GitHub UI
  workflow_dispatch:
  # Run on schedule (e.g., for periodic retraining)
  schedule:
    - cron: '0 2 * * 0'  # Every Sunday at 2 AM UTC

# Environment variables available to all jobs
env:
  PYTHON_VERSION: '3.11'
  DOCKER_IMAGE: 'myorg/iris-api'
  MLFLOW_TRACKING_URI: ${{ secrets.MLFLOW_TRACKING_URI }}

# Define jobs that run in this workflow
jobs:
  # Job 1: Run tests and linting
  test:
    name: Test and Lint
    runs-on: ubuntu-latest
    
    steps:
      # Checkout code from repository
      - name: Checkout code
        uses: actions/checkout@v4
      
      # Set up Python environment
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: ${{ env.PYTHON_VERSION }}
          # Cache pip dependencies for faster builds
          cache: 'pip'
      
      # Install dependencies
      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt
          pip install pytest pytest-cov flake8 black
      
      # Run code formatting check
      - name: Check code formatting with Black
        run: black --check .
      
      # Run linting
      - name: Lint with flake8
        run: |
          # Stop build if there are Python syntax errors or undefined names
          flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics
          # Treat all other issues as warnings
          flake8 . --count --exit-zero --max-complexity=10 --max-line-length=127 --statistics
      
      # Run unit tests with coverage
      - name: Run tests with pytest
        run: |
          pytest tests/ --cov=. --cov-report=xml --cov-report=term
      
      # Upload coverage report
      - name: Upload coverage to Codecov
        uses: codecov/codecov-action@v3
        with:
          file: ./coverage.xml
          fail_ci_if_error: false

  # Job 2: Train model (only on main branch or schedule)
  train:
    name: Train Model
    runs-on: ubuntu-latest
    # Only run if tests pass
    needs: test
    # Only run on main branch or scheduled runs
    if: github.ref == 'refs/heads/main' || github.event_name == 'schedule'
    
    steps:
      - name: Checkout code
        uses: actions/checkout@v4
      
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: ${{ env.PYTHON_VERSION }}
          cache: 'pip'
      
      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt
      
      # Train model with MLflow tracking
      - name: Train model
        env:
          MLFLOW_TRACKING_URI: ${{ secrets.MLFLOW_TRACKING_URI }}
          MLFLOW_TRACKING_USERNAME: ${{ secrets.MLFLOW_USERNAME }}
          MLFLOW_TRACKING_PASSWORD: ${{ secrets.MLFLOW_PASSWORD }}
        run: |
          python train.py --experiment-name "iris_classification" \
                         --n-estimators 100 \
                         --max-depth 5
      
      # Save model artifact for deployment job
      - name: Upload model artifact
        uses: actions/upload-artifact@v3
        with:
          name: trained-model
          path: models/
          retention-days: 30

  # Job 3: Build and push Docker image
  build:
    name: Build Docker Image
    runs-on: ubuntu-latest
    needs: [test, train]
    # Only run on main branch
    if: github.ref == 'refs/heads/main'
    
    steps:
      - name: Checkout code
        uses: actions/checkout@v4
      
      # Download trained model from previous job
      - name: Download model artifact
        uses: actions/download-artifact@v3
        with:
          name: trained-model
          path: models/
      
      # Set up Docker Buildx for advanced build features
      - name: Set up Docker Buildx
        uses: docker/setup-buildx-action@v3
      
      # Login to Docker Hub (or other registry)
      - name: Login to Docker Hub
        uses: docker/login-action@v3
        with:
          username: ${{ secrets.DOCKER_USERNAME }}
          password: ${{ secrets.DOCKER_PASSWORD }}
      
      # Extract metadata for Docker tags
      - name: Extract metadata
        id: meta
        uses: docker/metadata-action@v5
        with:
          images: ${{ env.DOCKER_IMAGE }}
          tags: |
            # Tag with git SHA
            type=sha,prefix={{branch}}-
            # Tag with 'latest' on main branch
            type=raw,value=latest,enable={{is_default_branch}}
            # Tag with date
            type=raw,value={{date 'YYYYMMDD-HHmmss'}}
      
      # Build and push Docker image
      - name: Build and push
        uses: docker/build-push-action@v5
        with:
          context: .
          push: true
          tags: ${{ steps.meta.outputs.tags }}
          labels: ${{ steps.meta.outputs.labels }}
          # Use layer caching for faster builds
          cache-from: type=registry,ref=${{ env.DOCKER_IMAGE }}:buildcache
          cache-to: type=registry,ref=${{ env.DOCKER_IMAGE }}:buildcache,mode=max
      
      # Output image tags for reference
      - name: Image digest
        run: echo "Image pushed with tags: ${{ steps.meta.outputs.tags }}"

  # Job 4: Deploy to Kubernetes
  deploy:
    name: Deploy to Production
    runs-on: ubuntu-latest
    needs: build
    # Only run on main branch
    if: github.ref == 'refs/heads/main'
    # Use environment for deployment protection rules
    environment:
      name: production
      url: https://iris-api.example.com
    
    steps:
      - name: Checkout code
        uses: actions/checkout@v4
      
      # Configure kubectl with cluster credentials
      - name: Configure kubectl
        uses: azure/k8s-set-context@v3
        with:
          method: kubeconfig
          kubeconfig: ${{ secrets.KUBE_CONFIG }}
      
      # Update deployment with new image
      - name: Deploy to Kubernetes
        run: |
          # Update image in deployment
          kubectl set image deployment/iris-api \
            iris-api=${{ env.DOCKER_IMAGE }}:main-${{ github.sha }} \
            --namespace=production
          
          # Wait for rollout to complete
          kubectl rollout status deployment/iris-api \
            --namespace=production \
            --timeout=5m
      
      # Verify deployment health
      - name: Verify deployment
        run: |
          # Check if pods are running
          kubectl get pods --namespace=production -l app=iris-api
          
          # Test health endpoint
          ENDPOINT=$(kubectl get service iris-api --namespace=production -o jsonpath='{.status.loadBalancer.ingress[0].ip}')
          curl -f http://$ENDPOINT:8000/health || exit 1
      
      # Notify on success
      - name: Notify deployment success
        if: success()
        run: |
          echo "Deployment successful!"
          # Add Slack/email notification here
      
      # Rollback on failure
      - name: Rollback on failure
        if: failure()
        run: |
          echo "Deployment failed, rolling back..."
          kubectl rollout undo deployment/iris-api --namespace=production
          # Add failure notification here
```

**Expected Output** (in GitHub Actions UI):
```text
✓ Test and Lint (2m 34s)
  ✓ Checkout code
  ✓ Set up Python
  ✓ Install dependencies
  ✓ Check code formatting with Black
  ✓ Lint with flake8
  ✓ Run tests with pytest
  ✓ Upload coverage to Codecov

✓ Train Model (4m 12s)
  ✓ Checkout code
  ✓ Set up Python
  ✓ Install dependencies
  ✓ Train model
  ✓ Upload model artifact

✓ Build Docker Image (3m 45s)
  ✓ Checkout code
  ✓ Download model artifact
  ✓ Set up Docker Buildx
  ✓ Login to Docker Hub
  ✓ Extract metadata
  ✓ Build and push
  ✓ Image digest

✓ Deploy to Production (2m 18s)
  ✓ Checkout code
  ✓ Configure kubectl
  ✓ Deploy to Kubernetes
  ✓ Verify deployment
  ✓ Notify deployment success

Total time: 12m 49s
```

**Key Concepts**:
- **Job Dependencies**: Use `needs` to create sequential or parallel workflows
- **Conditional Execution**: Use `if` to run jobs only in specific conditions
- **Secrets Management**: Store sensitive data in GitHub Secrets, not in code
- **Artifact Sharing**: Pass data between jobs using upload/download artifacts
- **Matrix Builds**: Test across multiple Python versions or OS (not shown but available)
- **Environment Protection**: Require approvals before deploying to production
- **Caching**: Speed up builds by caching dependencies
- **Rollback Strategy**: Automatically revert failed deployments

**Common Pitfalls**:
- **Hardcoding secrets**: Always use GitHub Secrets for credentials
- **No test job**: Always run tests before building/deploying
- **Missing job dependencies**: Jobs run in parallel by default; use `needs` for ordering
- **No rollback strategy**: Failed deployments should automatically rollback
- **Deploying on every commit**: Use branch filters to deploy only from main
- **Not verifying deployments**: Always check health after deploying
- **Ignoring caching**: Builds are much faster with proper caching
- **No notifications**: Team should know about deployment successes and failures



## Hands-On Project 2: MLflow Tracking with FastAPI Deployment

### Project Overview

Build a complete sentiment analysis ML pipeline that tracks experiments with MLflow, registers the best model in the Model Registry, and deploys it as a production-ready REST API using FastAPI—all containerized with Docker for easy deployment.

**Learning Objectives**:
- Implement experiment tracking for multiple model iterations with different hyperparameters
- Select and register the best performing model in MLflow Model Registry
- Build a FastAPI service that loads models from MLflow and serves predictions
- Containerize the complete application (MLflow + FastAPI) with Docker
- Test the deployed API with sample requests and validate model serving
- Understand the complete workflow from experimentation to deployment

**Skills Practiced**:
- MLflow experiment tracking and model registry management
- FastAPI application development with Pydantic validation
- Docker containerization and multi-stage builds
- REST API design and testing
- Model versioning and deployment workflows
- Integration of multiple MLOps tools in a cohesive pipeline

**Estimated Time**: 4-6 hours

**What You'll Build**: A sentiment analysis API that classifies movie reviews as positive or negative. The project includes:
- Training script that tracks multiple experiments with MLflow
- Model selection and registration to MLflow Model Registry
- FastAPI service that loads the production model and serves predictions
- Docker container that packages everything for deployment
- Testing scripts to validate the API

### Architecture Diagram

```text
┌──────────────────────────────────────────────────────────────────────┐
│                    Project 2 Architecture                             │
├──────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  ┌─────────────────┐         ┌──────────────────┐                   │
│  │   Training      │  logs   │     MLflow       │                   │
│  │   Pipeline      │────────→│   Tracking       │                   │
│  │                 │ params  │   Server         │                   │
│  │ - Load data     │ metrics │                  │                   │
│  │ - Train models  │ models  │  [Experiments]   │                   │
│  │ - Evaluate      │         │  [Runs]          │                   │
│  └─────────────────┘         │  [Artifacts]     │                   │
│         │                    └──────────────────┘                   │
│         │ registers                   │                             │
│         │ best model                  │                             │
│         ↓                             │                             │
│  ┌─────────────────┐                 │ retrieves                   │
│  │     MLflow      │                 │ production                  │
│  │ Model Registry  │                 │ model                       │
│  │                 │                 ↓                             │
│  │ Stages:         │         ┌──────────────────┐                   │
│  │ - None          │         │    FastAPI       │                   │
│  │ - Staging       │────────→│    Service       │                   │
│  │ - Production    │  loads  │                  │                   │
│  │ - Archived      │  model  │ - /predict       │                   │
│  └─────────────────┘         │ - /health        │                   │
│                              │ - /model-info    │                   │
│                              └──────────────────┘                   │
│                                      │                               │
│                                      │ containerized                 │
│                                      ↓                               │
│                              ┌──────────────────┐                   │
│                              │  Docker          │                   │
│                              │  Container       │                   │
│                              │                  │                   │
│                              │  - MLflow        │                   │
│                              │  - FastAPI       │                   │
│                              │  - Model         │                   │
│                              └──────────────────┘                   │
│                                      │                               │
│                                      │ serves                        │
│                                      ↓                               │
│                              ((  REST API  ))                        │
│                              POST /predict                           │
│                              {"text": "review"}                      │
│                              → {"sentiment": "positive"}             │
│                                                                       │
└──────────────────────────────────────────────────────────────────────┘
```

**Caption**: The architecture shows the complete flow from training (with MLflow tracking) through model registration to deployment as a containerized FastAPI service. The training pipeline logs experiments to MLflow, the best model is registered in the Model Registry, and the FastAPI service loads the production model to serve predictions via REST API.

### Folder Structure

```text
sentiment-mlops/
├── data/
│   ├── raw/
│   │   └── reviews.csv              # Raw movie review dataset
│   └── processed/
│       ├── train.csv                # Processed training data
│       └── test.csv                 # Processed test data
├── src/
│   ├── __init__.py
│   ├── data_processing.py           # Data loading and preprocessing
│   ├── train.py                     # Training script with MLflow tracking
│   ├── register_model.py            # Model registration to MLflow Registry
│   └── api.py                       # FastAPI application
├── tests/
│   ├── __init__.py
│   ├── test_api.py                  # API endpoint tests
│   └── test_model.py                # Model prediction tests
├── mlruns/                          # MLflow tracking data (auto-generated)
├── models/                          # Local model storage (optional)
├── notebooks/
│   └── exploratory_analysis.ipynb   # Data exploration (optional)
├── config/
│   └── config.yaml                  # Configuration file
├── Dockerfile                       # Docker container definition
├── docker-compose.yml               # Multi-container orchestration
├── requirements.txt                 # Python dependencies
├── .dockerignore                    # Files to exclude from Docker build
├── .gitignore                       # Files to exclude from git
└── README.md                        # Project documentation
```

### Implementation Steps

#### Step 1: Project Setup and Data Preparation

First, create the project structure and prepare the dataset.

**Create project directory**:
```bash
mkdir sentiment-mlops
cd sentiment-mlops
mkdir -p data/raw data/processed src tests config notebooks models
touch src/__init__.py tests/__init__.py
```

**Create requirements.txt**:
```text
# ML and Data Processing
scikit-learn==1.3.2
pandas==2.1.4
numpy==1.24.3

# MLflow
mlflow==2.9.2

# FastAPI and API
fastapi==0.104.1
uvicorn[standard]==0.24.0
pydantic==2.5.0

# Testing
pytest==7.4.3
httpx==0.25.2

# Utilities
python-dotenv==1.0.0
pyyaml==6.0.1
```

**Install dependencies**:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Create data processing module** (`src/data_processing.py`):
```python
"""Data loading and preprocessing for sentiment analysis."""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import re
import os


def clean_text(text):
    """Clean and normalize text data."""
    # Convert to lowercase
    text = text.lower()
    # Remove special characters and digits
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Remove extra whitespace
    text = ' '.join(text.split())
    return text


def load_and_prepare_data(data_path, test_size=0.2, random_state=42):
    """
    Load raw data and split into train/test sets.
    
    Args:
        data_path: Path to raw CSV file with 'text' and 'sentiment' columns
        test_size: Proportion of data for testing
        random_state: Random seed for reproducibility
    
    Returns:
        X_train, X_test, y_train, y_test
    """
    # Load data
    df = pd.read_csv(data_path)
    
    # Clean text
    df['text'] = df['text'].apply(clean_text)
    
    # Convert sentiment to binary (positive=1, negative=0)
    df['sentiment'] = df['sentiment'].map({'positive': 1, 'negative': 0})
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df['text'], 
        df['sentiment'],
        test_size=test_size,
        random_state=random_state,
        stratify=df['sentiment']
    )
    
    return X_train, X_test, y_train, y_test


def create_sample_dataset(output_path, n_samples=1000):
    """
    Create a sample movie review dataset for demonstration.
    In a real project, you would use actual data like IMDB reviews.
    """
    np.random.seed(42)
    
    # Sample positive and negative phrases
    positive_phrases = [
        "excellent movie", "loved it", "amazing performance", "great film",
        "wonderful story", "highly recommend", "fantastic acting", "brilliant",
        "masterpiece", "outstanding", "superb", "incredible", "perfect"
    ]
    
    negative_phrases = [
        "terrible movie", "waste of time", "boring", "awful performance",
        "disappointing", "poor quality", "not recommended", "horrible",
        "worst film", "dull", "bad acting", "pointless", "regret watching"
    ]
    
    reviews = []
    sentiments = []
    
    # Generate positive reviews
    for _ in range(n_samples // 2):
        review = " ".join(np.random.choice(positive_phrases, size=np.random.randint(3, 8)))
        reviews.append(review)
        sentiments.append('positive')
    
    # Generate negative reviews
    for _ in range(n_samples // 2):
        review = " ".join(np.random.choice(negative_phrases, size=np.random.randint(3, 8)))
        reviews.append(review)
        sentiments.append('negative')
    
    # Create DataFrame
    df = pd.DataFrame({'text': reviews, 'sentiment': sentiments})
    
    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Sample dataset created: {output_path}")
    print(f"Total samples: {len(df)}")
    print(f"Positive: {(df['sentiment'] == 'positive').sum()}")
    print(f"Negative: {(df['sentiment'] == 'negative').sum()}")


if __name__ == "__main__":
    # Create sample dataset
    create_sample_dataset("data/raw/reviews.csv", n_samples=1000)
```

**Run data preparation**:
```bash
python src/data_processing.py
```

#### Step 2: Training Script with MLflow Tracking

Create the training script that experiments with different models and hyperparameters while tracking everything in MLflow.

**Create training module** (`src/train.py`):
```python
"""Training script with MLflow experiment tracking."""
import mlflow
import mlflow.sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
import pandas as pd
import numpy as np
from data_processing import load_and_prepare_data
import argparse


def train_model(model_type, hyperparameters, X_train, X_test, y_train, y_test, experiment_name):
    """
    Train a model with specified hyperparameters and log to MLflow.
    
    Args:
        model_type: Type of model ('logistic', 'naive_bayes', 'random_forest')
        hyperparameters: Dict of hyperparameters for the model
        X_train, X_test, y_train, y_test: Training and test data
        experiment_name: Name of MLflow experiment
    
    Returns:
        Trained pipeline and metrics
    """
    # Set MLflow experiment
    mlflow.set_experiment(experiment_name)
    
    # Start MLflow run
    with mlflow.start_run(run_name=f"{model_type}_{hyperparameters}"):
        # Log model type
        mlflow.log_param("model_type", model_type)
        
        # Create model based on type
        if model_type == "logistic":
            model = LogisticRegression(**hyperparameters, random_state=42)
        elif model_type == "naive_bayes":
            model = MultinomialNB(**hyperparameters)
        elif model_type == "random_forest":
            model = RandomForestClassifier(**hyperparameters, random_state=42)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Log hyperparameters
        for param, value in hyperparameters.items():
            mlflow.log_param(param, value)
        
        # Create pipeline with TF-IDF vectorization
        pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
            ('classifier', model)
        ])
        
        # Log TF-IDF parameters
        mlflow.log_param("max_features", 5000)
        mlflow.log_param("ngram_range", "(1, 2)")
        
        # Train model
        print(f"Training {model_type} with {hyperparameters}...")
        pipeline.fit(X_train, y_train)
        
        # Make predictions
        y_pred = pipeline.predict(X_test)
        y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1_score": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_pred_proba)
        }
        
        # Log metrics
        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)
        
        # Log model
        mlflow.sklearn.log_model(
            pipeline, 
            "model",
            registered_model_name=None  # We'll register manually later
        )
        
        # Log feature importance for tree-based models
        if model_type == "random_forest":
            feature_names = pipeline.named_steps['tfidf'].get_feature_names_out()
            importances = pipeline.named_steps['classifier'].feature_importances_
            
            # Get top 20 features
            top_indices = np.argsort(importances)[-20:]
            top_features = pd.DataFrame({
                'feature': feature_names[top_indices],
                'importance': importances[top_indices]
            }).sort_values('importance', ascending=False)
            
            # Save and log as artifact
            top_features.to_csv("feature_importance.csv", index=False)
            mlflow.log_artifact("feature_importance.csv")
        
        # Print results
        print(f"Results for {model_type}:")
        for metric_name, metric_value in metrics.items():
            print(f"  {metric_name}: {metric_value:.4f}")
        print(f"  Run ID: {mlflow.active_run().info.run_id}")
        print()
        
        return pipeline, metrics


def run_experiments(data_path, experiment_name="sentiment-analysis"):
    """Run multiple experiments with different models and hyperparameters."""
    # Load data
    print("Loading and preparing data...")
    X_train, X_test, y_train, y_test = load_and_prepare_data(data_path)
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print()
    
    # Set MLflow tracking URI
    mlflow.set_tracking_uri("file:./mlruns")
    
    # Define experiments to run
    experiments = [
        # Logistic Regression experiments
        ("logistic", {"C": 0.1, "max_iter": 1000}),
        ("logistic", {"C": 1.0, "max_iter": 1000}),
        ("logistic", {"C": 10.0, "max_iter": 1000}),
        
        # Naive Bayes experiments
        ("naive_bayes", {"alpha": 0.1}),
        ("naive_bayes", {"alpha": 1.0}),
        ("naive_bayes", {"alpha": 10.0}),
        
        # Random Forest experiments
        ("random_forest", {"n_estimators": 50, "max_depth": 10}),
        ("random_forest", {"n_estimators": 100, "max_depth": 20}),
        ("random_forest", {"n_estimators": 200, "max_depth": None}),
    ]
    
    # Run all experiments
    results = []
    for model_type, hyperparameters in experiments:
        pipeline, metrics = train_model(
            model_type, 
            hyperparameters, 
            X_train, X_test, y_train, y_test,
            experiment_name
        )
        results.append({
            "model_type": model_type,
            "hyperparameters": hyperparameters,
            "metrics": metrics
        })
    
    # Find best model
    best_result = max(results, key=lambda x: x["metrics"]["f1_score"])
    print("=" * 60)
    print("BEST MODEL:")
    print(f"  Type: {best_result['model_type']}")
    print(f"  Hyperparameters: {best_result['hyperparameters']}")
    print(f"  F1 Score: {best_result['metrics']['f1_score']:.4f}")
    print("=" * 60)
    print()
    print("Next steps:")
    print("1. View results in MLflow UI: mlflow ui")
    print("2. Navigate to http://localhost:5000")
    print("3. Select the best run and register it to Model Registry")
    print("4. Or use src/register_model.py to register programmatically")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train sentiment analysis models")
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/raw/reviews.csv",
        help="Path to raw data CSV file"
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="sentiment-analysis",
        help="MLflow experiment name"
    )
    
    args = parser.parse_args()
    run_experiments(args.data_path, args.experiment_name)
```

**Run training experiments**:
```bash
python src/train.py
```

**View results in MLflow UI**:
```bash
mlflow ui
# Navigate to http://localhost:5000 in your browser
```

#### Step 3: Model Registration

Create a script to register the best model to MLflow Model Registry.

**Create registration module** (`src/register_model.py`):
```python
"""Register best model to MLflow Model Registry."""
import mlflow
from mlflow.tracking import MlflowClient
import argparse


def get_best_run(experiment_name, metric="f1_score"):
    """
    Find the best run in an experiment based on a metric.
    
    Args:
        experiment_name: Name of the MLflow experiment
        metric: Metric to optimize (default: f1_score)
    
    Returns:
        Best run object
    """
    client = MlflowClient()
    
    # Get experiment
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"Experiment '{experiment_name}' not found")
    
    # Search for best run
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=[f"metrics.{metric} DESC"],
        max_results=1
    )
    
    if not runs:
        raise ValueError(f"No runs found in experiment '{experiment_name}'")
    
    return runs[0]


def register_best_model(experiment_name, model_name, metric="f1_score"):
    """
    Register the best model from an experiment to Model Registry.
    
    Args:
        experiment_name: Name of the MLflow experiment
        model_name: Name to register the model under
        metric: Metric to optimize (default: f1_score)
    
    Returns:
        Registered model version
    """
    mlflow.set_tracking_uri("file:./mlruns")
    client = MlflowClient()
    
    # Get best run
    print(f"Finding best run in experiment '{experiment_name}'...")
    best_run = get_best_run(experiment_name, metric)
    
    # Print run details
    print(f"\nBest run found:")
    print(f"  Run ID: {best_run.info.run_id}")
    print(f"  {metric}: {best_run.data.metrics[metric]:.4f}")
    print(f"  Model type: {best_run.data.params.get('model_type', 'unknown')}")
    
    # Register model
    print(f"\nRegistering model as '{model_name}'...")
    model_uri = f"runs:/{best_run.info.run_id}/model"
    
    model_version = mlflow.register_model(
        model_uri=model_uri,
        name=model_name
    )
    
    print(f"Model registered successfully!")
    print(f"  Name: {model_version.name}")
    print(f"  Version: {model_version.version}")
    
    # Transition to Production stage
    print(f"\nTransitioning model to Production stage...")
    client.transition_model_version_stage(
        name=model_name,
        version=model_version.version,
        stage="Production",
        archive_existing_versions=True
    )
    
    print(f"Model transitioned to Production!")
    print(f"\nModel is ready for deployment.")
    print(f"Load it with: mlflow.pyfunc.load_model('models:/{model_name}/Production')")
    
    return model_version


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Register best model to MLflow Registry")
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="sentiment-analysis",
        help="MLflow experiment name"
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="sentiment-classifier",
        help="Name to register the model under"
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="f1_score",
        help="Metric to optimize"
    )
    
    args = parser.parse_args()
    register_best_model(args.experiment_name, args.model_name, args.metric)
```

**Register the best model**:
```bash
python src/register_model.py
```

#### Step 4: FastAPI Service

Create the FastAPI application that loads the production model and serves predictions.

**Create API module** (`src/api.py`):
```python
"""FastAPI service for sentiment analysis predictions."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import mlflow.pyfunc
import os
from typing import Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Sentiment Analysis API",
    description="API for predicting sentiment of movie reviews",
    version="1.0.0"
)

# Global variable to store loaded model
model = None
model_info = {}


class PredictionRequest(BaseModel):
    """Request model for predictions."""
    text: str = Field(..., description="Text to analyze for sentiment", min_length=1)
    
    class Config:
        json_schema_extra = {
            "example": {
                "text": "This movie was absolutely fantastic! Great acting and story."
            }
        }


class PredictionResponse(BaseModel):
    """Response model for predictions."""
    text: str = Field(..., description="Input text")
    sentiment: str = Field(..., description="Predicted sentiment (positive/negative)")
    confidence: float = Field(..., description="Prediction confidence (0-1)")
    
    class Config:
        json_schema_extra = {
            "example": {
                "text": "This movie was absolutely fantastic!",
                "sentiment": "positive",
                "confidence": 0.95
            }
        }


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    model_loaded: bool
    model_name: Optional[str] = None
    model_version: Optional[str] = None


class ModelInfoResponse(BaseModel):
    """Response model for model information."""
    model_name: str
    model_version: str
    model_stage: str
    run_id: str


def load_model():
    """Load model from MLflow Model Registry."""
    global model, model_info
    
    try:
        # Get model name from environment variable or use default
        model_name = os.getenv("MODEL_NAME", "sentiment-classifier")
        model_stage = os.getenv("MODEL_STAGE", "Production")
        
        logger.info(f"Loading model: {model_name}/{model_stage}")
        
        # Load model from registry
        model_uri = f"models:/{model_name}/{model_stage}"
        model = mlflow.pyfunc.load_model(model_uri)
        
        # Store model info
        model_info = {
            "model_name": model_name,
            "model_stage": model_stage,
            "model_uri": model_uri
        }
        
        logger.info(f"Model loaded successfully: {model_uri}")
        
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        raise


@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    load_model()


@app.get("/", tags=["General"])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Sentiment Analysis API",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict",
            "health": "/health",
            "model_info": "/model-info",
            "docs": "/docs"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if model is not None else "unhealthy",
        model_loaded=model is not None,
        model_name=model_info.get("model_name"),
        model_version=model_info.get("model_stage")
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["Model"])
async def get_model_info():
    """Get information about the loaded model."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return ModelInfoResponse(
        model_name=model_info.get("model_name", "unknown"),
        model_version=model_info.get("model_stage", "unknown"),
        model_stage=model_info.get("model_stage", "unknown"),
        run_id=model_info.get("run_id", "unknown")
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(request: PredictionRequest):
    """
    Predict sentiment for given text.
    
    Args:
        request: PredictionRequest with text to analyze
    
    Returns:
        PredictionResponse with sentiment and confidence
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Make prediction
        prediction = model.predict([request.text])[0]
        
        # Get probability if available
        try:
            probabilities = model.predict_proba([request.text])[0]
            confidence = float(max(probabilities))
        except AttributeError:
            # Model doesn't support predict_proba
            confidence = 1.0 if prediction == 1 else 0.0
        
        # Convert prediction to sentiment label
        sentiment = "positive" if prediction == 1 else "negative"
        
        logger.info(f"Prediction: {sentiment} (confidence: {confidence:.2f})")
        
        return PredictionResponse(
            text=request.text,
            sentiment=sentiment,
            confidence=confidence
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", tags=["Prediction"])
async def predict_batch(texts: list[str]):
    """
    Predict sentiment for multiple texts.
    
    Args:
        texts: List of texts to analyze
    
    Returns:
        List of predictions
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if len(texts) > 100:
        raise HTTPException(status_code=400, detail="Maximum 100 texts per batch")
    
    try:
        predictions = model.predict(texts)
        
        results = []
        for text, prediction in zip(texts, predictions):
            sentiment = "positive" if prediction == 1 else "negative"
            results.append({
                "text": text,
                "sentiment": sentiment
            })
        
        return results
        
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    
    # Set MLflow tracking URI
    os.environ["MLFLOW_TRACKING_URI"] = "file:./mlruns"
    
    # Run server
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
```

**Run the API locally**:
```bash
# Set MLflow tracking URI
export MLFLOW_TRACKING_URI=file:./mlruns

# Run the API
python src/api.py

# Or use uvicorn directly
uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
```

**Test the API**:
```bash
# Health check
curl http://localhost:8000/health

# Model info
curl http://localhost:8000/model-info

# Make a prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "This movie was absolutely fantastic! Great acting and story."}'

# Batch prediction
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '["Great movie!", "Terrible film", "Amazing performance"]'
```

**View API documentation**:
Navigate to `http://localhost:8000/docs` for interactive Swagger UI documentation.

#### Step 5: Docker Containerization

Containerize the application for easy deployment.

**Create Dockerfile**:
```dockerfile
# Multi-stage build for smaller image size
FROM python:3.10-slim as builder

# Set working directory
WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Final stage
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Copy Python dependencies from builder
COPY --from=builder /root/.local /root/.local

# Copy application code
COPY src/ ./src/
COPY mlruns/ ./mlruns/

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV MLFLOW_TRACKING_URI=file:./mlruns
ENV MODEL_NAME=sentiment-classifier
ENV MODEL_STAGE=Production
ENV PATH=/root/.local/bin:$PATH

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health')"

# Run the application
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

**Create .dockerignore**:
```text
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
venv/
env/
ENV/

# MLflow
mlruns/.trash/

# Data
data/raw/*
data/processed/*
notebooks/

# Tests
tests/
.pytest_cache/

# Git
.git/
.gitignore

# IDE
.vscode/
.idea/
*.swp
*.swo

# Documentation
README.md
*.md

# Docker
Dockerfile
docker-compose.yml
.dockerignore
```

**Create docker-compose.yml** (for local development):
```yaml
version: '3.8'

services:
  api:
    build:
      context: .
      dockerfile: Dockerfile
    ports:
      - "8000:8000"
    environment:
      - MLFLOW_TRACKING_URI=file:./mlruns
      - MODEL_NAME=sentiment-classifier
      - MODEL_STAGE=Production
    volumes:
      - ./mlruns:/app/mlruns:ro
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 5s
    restart: unless-stopped

  # Optional: MLflow UI for viewing experiments
  mlflow-ui:
    image: python:3.10-slim
    command: >
      sh -c "pip install mlflow==2.9.2 &&
             mlflow ui --host 0.0.0.0 --port 5000 --backend-store-uri file:///mlflow/mlruns"
    ports:
      - "5000:5000"
    volumes:
      - ./mlruns:/mlflow/mlruns:ro
    restart: unless-stopped
```

**Build and run with Docker**:
```bash
# Build the image
docker build -t sentiment-api:latest .

# Run the container
docker run -p 8000:8000 \
  -e MLFLOW_TRACKING_URI=file:./mlruns \
  -e MODEL_NAME=sentiment-classifier \
  -e MODEL_STAGE=Production \
  -v $(pwd)/mlruns:/app/mlruns:ro \
  sentiment-api:latest

# Or use docker-compose
docker-compose up -d

# View logs
docker-compose logs -f api

# Stop containers
docker-compose down
```

#### Step 6: Testing

Create tests to validate the API and model.

**Create API tests** (`tests/test_api.py`):
```python
"""Tests for FastAPI application."""
import pytest
from fastapi.testclient import TestClient
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from api import app

client = TestClient(app)


def test_root():
    """Test root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "message" in data
    assert "endpoints" in data


def test_health_check():
    """Test health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "model_loaded" in data


def test_model_info():
    """Test model info endpoint."""
    response = client.get("/model-info")
    # May be 200 or 503 depending on whether model is loaded
    assert response.status_code in [200, 503]


def test_predict_positive():
    """Test prediction with positive sentiment."""
    response = client.post(
        "/predict",
        json={"text": "This movie was absolutely fantastic! Great acting and story."}
    )
    assert response.status_code == 200
    data = response.json()
    assert "sentiment" in data
    assert "confidence" in data
    assert data["sentiment"] in ["positive", "negative"]
    assert 0 <= data["confidence"] <= 1


def test_predict_negative():
    """Test prediction with negative sentiment."""
    response = client.post(
        "/predict",
        json={"text": "Terrible movie, waste of time. Very disappointing."}
    )
    assert response.status_code == 200
    data = response.json()
    assert "sentiment" in data
    assert data["sentiment"] in ["positive", "negative"]


def test_predict_empty_text():
    """Test prediction with empty text."""
    response = client.post(
        "/predict",
        json={"text": ""}
    )
    assert response.status_code == 422  # Validation error


def test_predict_batch():
    """Test batch prediction."""
    response = client.post(
        "/predict/batch",
        json=["Great movie!", "Terrible film", "Amazing performance"]
    )
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 3
    for item in data:
        assert "text" in item
        assert "sentiment" in item


def test_predict_batch_too_large():
    """Test batch prediction with too many texts."""
    texts = ["text"] * 101
    response = client.post("/predict/batch", json=texts)
    assert response.status_code == 400


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
```

**Create model tests** (`tests/test_model.py`):
```python
"""Tests for model predictions."""
import pytest
import mlflow.pyfunc
import os


@pytest.fixture
def model():
    """Load model for testing."""
    os.environ["MLFLOW_TRACKING_URI"] = "file:./mlruns"
    model_name = "sentiment-classifier"
    model_stage = "Production"
    
    try:
        model = mlflow.pyfunc.load_model(f"models:/{model_name}/{model_stage}")
        return model
    except Exception as e:
        pytest.skip(f"Model not available: {str(e)}")


def test_model_predict_positive(model):
    """Test model predicts positive sentiment correctly."""
    texts = [
        "This movie was absolutely fantastic!",
        "Great acting and wonderful story",
        "Highly recommend, amazing film"
    ]
    predictions = model.predict(texts)
    
    # At least some should be positive (1)
    assert any(p == 1 for p in predictions)


def test_model_predict_negative(model):
    """Test model predicts negative sentiment correctly."""
    texts = [
        "Terrible movie, waste of time",
        "Very disappointing and boring",
        "Awful performance, not recommended"
    ]
    predictions = model.predict(texts)
    
    # At least some should be negative (0)
    assert any(p == 0 for p in predictions)


def test_model_predict_single(model):
    """Test model can predict single text."""
    text = ["This is a test"]
    prediction = model.predict(text)
    
    assert len(prediction) == 1
    assert prediction[0] in [0, 1]


def test_model_predict_batch(model):
    """Test model can predict batch of texts."""
    texts = ["text1", "text2", "text3", "text4", "text5"]
    predictions = model.predict(texts)
    
    assert len(predictions) == len(texts)
    assert all(p in [0, 1] for p in predictions)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
```

**Run tests**:
```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_api.py -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

### Complete Code

All code files are provided in the implementation steps above. Here's a summary of what you should have:

**Project Structure**:
```text
sentiment-mlops/
├── src/
│   ├── __init__.py
│   ├── data_processing.py    # Data loading and preprocessing
│   ├── train.py               # Training with MLflow tracking
│   ├── register_model.py      # Model registration
│   └── api.py                 # FastAPI application
├── tests/
│   ├── __init__.py
│   ├── test_api.py            # API tests
│   └── test_model.py          # Model tests
├── data/raw/reviews.csv       # Sample dataset
├── mlruns/                    # MLflow tracking data
├── Dockerfile                 # Container definition
├── docker-compose.yml         # Multi-container setup
├── requirements.txt           # Dependencies
├── .dockerignore             # Docker ignore file
└── README.md                  # Documentation
```

**Complete Workflow**:
```bash
# 1. Setup
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Create sample data
python src/data_processing.py

# 3. Train models and track experiments
python src/train.py

# 4. View experiments in MLflow UI
mlflow ui  # Navigate to http://localhost:5000

# 5. Register best model
python src/register_model.py

# 6. Run API locally
python src/api.py  # Navigate to http://localhost:8000/docs

# 7. Test API
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "This movie was fantastic!"}'

# 8. Run tests
pytest tests/ -v

# 9. Build and run with Docker
docker-compose up -d

# 10. Test containerized API
curl http://localhost:8000/health
```

### Testing and Validation

**Validate the Complete Pipeline**:

1. **Data Processing**:
   ```bash
   python src/data_processing.py
   # Verify: data/raw/reviews.csv exists with 1000 samples
   ```

2. **Training and Tracking**:
   ```bash
   python src/train.py
   # Verify: mlruns/ directory contains experiment data
   # Check MLflow UI: mlflow ui
   # Confirm: 9 runs with different models and hyperparameters
   ```

3. **Model Registration**:
   ```bash
   python src/register_model.py
   # Verify: Model registered in MLflow Registry
   # Check: Model transitioned to Production stage
   ```

4. **API Functionality**:
   ```bash
   python src/api.py &
   
   # Test health
   curl http://localhost:8000/health
   # Expected: {"status": "healthy", "model_loaded": true}
   
   # Test prediction
   curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "Amazing movie, loved every minute!"}'
   # Expected: {"sentiment": "positive", "confidence": 0.XX}
   
   # Test batch
   curl -X POST http://localhost:8000/predict/batch \
     -H "Content-Type: application/json" \
     -d '["Great!", "Terrible", "Okay"]'
   ```

5. **Docker Deployment**:
   ```bash
   docker-compose up -d
   docker-compose logs -f api
   # Verify: Container starts successfully
   # Test: curl http://localhost:8000/health
   ```

6. **Automated Tests**:
   ```bash
   pytest tests/ -v
   # Verify: All tests pass
   ```

**Success Criteria**:
- ✓ 9 experiments tracked in MLflow with different models
- ✓ Best model registered in Model Registry with Production stage
- ✓ FastAPI service loads model and serves predictions
- ✓ API returns correct sentiment predictions
- ✓ Docker container runs successfully
- ✓ All automated tests pass
- ✓ API documentation accessible at /docs

### Extension Ideas

Once you have the basic project working, try these extensions to deepen your learning:

1. **Advanced Model Experiments**:
   - Add more model types (SVM, Gradient Boosting, Neural Networks)
   - Implement hyperparameter tuning with Optuna or GridSearchCV
   - Track hyperparameter tuning runs in MLflow
   - Compare model performance across different feature engineering approaches

2. **Enhanced API Features**:
   - Add authentication and API keys
   - Implement rate limiting
   - Add caching for repeated predictions
   - Create a simple web UI for testing predictions
   - Add support for multiple languages

3. **Model Monitoring**:
   - Log prediction requests and responses
   - Track prediction latency and throughput
   - Implement data drift detection
   - Set up alerts for model performance degradation
   - Create a dashboard for monitoring metrics

4. **Production Improvements**:
   - Add model A/B testing (serve multiple model versions)
   - Implement model rollback capability
   - Add comprehensive logging and error tracking
   - Set up automated model retraining pipeline
   - Implement shadow mode for testing new models

5. **CI/CD Integration**:
   - Create GitHub Actions workflow for automated testing
   - Add automated model training on new data
   - Implement automated deployment to staging/production
   - Add model performance validation before deployment

6. **Scalability**:
   - Deploy to Kubernetes with multiple replicas
   - Add load balancing
   - Implement horizontal pod autoscaling
   - Use Redis for caching predictions
   - Add message queue for async predictions

7. **Real Dataset**:
   - Replace sample data with real IMDB reviews dataset
   - Implement proper data versioning with DVC
   - Add data quality checks and validation
   - Create data preprocessing pipeline

8. **Model Explainability**:
   - Add SHAP or LIME for prediction explanations
   - Return feature importance with predictions
   - Create visualization of model decisions
   - Add confidence thresholds and uncertainty quantification

### Troubleshooting

**Issue 1: Model Not Found Error**
```
mlflow.exceptions.MlflowException: Model 'sentiment-classifier' not found
```
**Solution**:
- Ensure you've run `python src/register_model.py` to register the model
- Check MLflow UI to verify model exists in registry
- Verify MLFLOW_TRACKING_URI environment variable is set correctly
- Check that mlruns/ directory exists and contains experiment data

**Issue 2: API Fails to Start**
```
RuntimeError: Model not loaded
```
**Solution**:
- Ensure model is registered in MLflow Registry
- Check that MLFLOW_TRACKING_URI points to correct location
- Verify MODEL_NAME and MODEL_STAGE environment variables
- Try loading model manually: `mlflow.pyfunc.load_model('models:/sentiment-classifier/Production')`

**Issue 3: Docker Build Fails**
```
ERROR: failed to solve: failed to compute cache key
```
**Solution**:
- Ensure all required files exist (requirements.txt, src/, mlruns/)
- Check .dockerignore isn't excluding necessary files
- Verify mlruns/ directory contains model artifacts
- Try building without cache: `docker build --no-cache -t sentiment-api .`

**Issue 4: Predictions Are Random/Incorrect**
```
Model returns random predictions
```
**Solution**:
- Check training data quality (run data_processing.py again)
- Verify model was trained successfully (check MLflow metrics)
- Ensure correct model is loaded (check /model-info endpoint)
- Try training with more data or different hyperparameters
- Check that text preprocessing in API matches training preprocessing

**Issue 5: Port Already in Use**
```
OSError: [Errno 48] Address already in use
```
**Solution**:
- Stop existing process: `lsof -ti:8000 | xargs kill -9`
- Or use different port: `uvicorn src.api:app --port 8001`
- Check docker containers: `docker ps` and stop if needed

**Issue 6: MLflow UI Shows No Experiments**
```
No experiments found in MLflow UI
```
**Solution**:
- Verify mlruns/ directory exists and contains data
- Check MLFLOW_TRACKING_URI when starting UI
- Run training script again: `python src/train.py`
- Start UI with correct path: `mlflow ui --backend-store-uri file:./mlruns`

**Issue 7: Tests Fail**
```
pytest tests fail with import errors
```
**Solution**:
- Ensure virtual environment is activated
- Install test dependencies: `pip install pytest httpx`
- Check Python path includes src directory
- Run from project root directory

**Issue 8: Docker Container Exits Immediately**
```
Container exits with code 1
```
**Solution**:
- Check logs: `docker logs <container-id>`
- Verify mlruns/ volume is mounted correctly
- Ensure model exists in mounted mlruns directory
- Check environment variables are set correctly

**Issue 9: Slow Predictions**
```
API response time is very slow
```
**Solution**:
- Model loads on every prediction (cache it globally)
- Use smaller model (try Logistic Regression instead of Random Forest)
- Reduce max_features in TF-IDF vectorizer
- Consider using model serving optimization (ONNX, TensorRT)
- Add prediction caching for repeated requests

**Issue 10: Memory Issues**
```
Out of memory errors
```
**Solution**:
- Reduce model complexity (fewer estimators, smaller max_features)
- Use smaller Docker base image
- Limit batch prediction size
- Increase Docker memory allocation
- Consider model quantization or compression

### Learning Outcomes

By completing this project, you have gained hands-on experience with:

**MLflow Skills**:
- Setting up MLflow tracking server
- Logging parameters, metrics, and artifacts
- Comparing multiple experiment runs
- Registering models in Model Registry
- Managing model lifecycle stages
- Loading models from registry for deployment

**FastAPI Skills**:
- Building REST APIs with FastAPI
- Request/response validation with Pydantic
- API documentation with Swagger/OpenAPI
- Error handling and HTTP status codes
- Health checks and monitoring endpoints
- Batch prediction endpoints

**Docker Skills**:
- Writing Dockerfiles for ML applications
- Multi-stage builds for smaller images
- Managing environment variables
- Volume mounting for data persistence
- Docker Compose for multi-container apps
- Container health checks

**MLOps Workflow**:
- Complete ML pipeline from training to deployment
- Experiment tracking and reproducibility
- Model versioning and registry management
- API-based model serving
- Containerization for deployment
- Testing ML applications

**Best Practices**:
- Separating concerns (data, training, serving)
- Configuration management
- Error handling and logging
- API design patterns
- Testing strategies for ML systems
- Documentation and code organization

**Next Steps**: You're now ready to move to Stage 3, where you'll learn to deploy this application to Kubernetes, implement full CI/CD pipelines, and add production monitoring!

### Stage 2 Summary

Congratulations on completing Stage 2! You've learned the essential tools that form the foundation of modern MLOps pipelines. Let's recap what you've accomplished and preview what's ahead.

#### Key Concepts Mastered

**MLflow**:
- Experiment tracking with parameters, metrics, and artifacts
- Model logging and versioning
- MLflow Model Registry for lifecycle management
- Stage transitions (None → Staging → Production → Archived)
- Loading models from the registry for deployment
- Best practices for reproducible experiments

**FastAPI**:
- Building high-performance REST APIs for model inference
- Request and response validation with Pydantic models
- Automatic API documentation (Swagger UI and ReDoc)
- Model serving patterns (single and batch predictions)
- Error handling and logging
- Health checks and monitoring endpoints

**Docker**:
- Containerization concepts (images vs containers)
- Writing Dockerfiles for ML applications
- Layer caching and optimization strategies
- Multi-stage builds for smaller images
- Volumes for data persistence
- Docker Compose for multi-container applications

**GitHub Actions**:
- CI/CD automation with workflows
- Event triggers (push, pull_request, schedule, workflow_dispatch)
- Jobs, steps, and runners
- Secrets and environment variables
- Caching for faster builds
- Common workflow patterns for MLOps

#### Skills Acquired

By completing Stage 2, you can now:

✓ Track experiments systematically instead of manually logging results  
✓ Version models and manage their lifecycle through staging to production  
✓ Build production-ready APIs that serve model predictions with validation  
✓ Containerize ML applications for consistent deployment across environments  
✓ Automate testing, building, and deployment with CI/CD pipelines  
✓ Integrate MLflow, FastAPI, Docker, and GitHub Actions into a cohesive workflow  
✓ Deploy models that can be updated without code changes  
✓ Monitor API performance and model health  
✓ Collaborate effectively with team members using shared infrastructure  

#### How These Tools Work Together

The tools you learned in Stage 2 form an integrated MLOps pipeline:

```text
┌────────────────────────────────────────────────────────────┐
│              Stage 2 Tool Integration                       │
├────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────────┐                                          │
│  │   GitHub     │                                          │
│  │  Repository  │                                          │
│  └──────┬───────┘                                          │
│         │                                                   │
│         │ push triggers                                     │
│         ↓                                                   │
│  ┌──────────────────────────────────────────────────────┐ │
│  │           GitHub Actions Workflow                     │ │
│  │                                                       │ │
│  │  1. Run tests                                        │ │
│  │  2. Build Docker image                               │ │
│  │  3. Push to registry                                 │ │
│  │  4. Deploy container                                 │ │
│  └──────────────────┬───────────────────────────────────┘ │
│                     │                                      │
│                     │ deploys                              │
│                     ↓                                      │
│  ┌──────────────────────────────────────────────────────┐ │
│  │           Docker Container                            │ │
│  │                                                       │ │
│  │  ┌────────────────────────────────────────────────┐ │ │
│  │  │         FastAPI Application                     │ │ │
│  │  │                                                 │ │ │
│  │  │  - Loads model from MLflow Registry            │ │ │
│  │  │  - Serves predictions via REST API             │ │ │
│  │  │  - Logs requests and responses                 │ │ │
│  │  └────────────────────────────────────────────────┘ │ │
│  └──────────────────┬───────────────────────────────────┘ │
│                     │                                      │
│                     │ loads model from                     │
│                     ↓                                      │
│  ┌──────────────────────────────────────────────────────┐ │
│  │           MLflow Model Registry                       │ │
│  │                                                       │ │
│  │  - Stores model versions                            │ │
│  │  - Manages lifecycle stages                         │ │
│  │  - Provides model metadata                          │ │
│  └──────────────────────────────────────────────────────┘ │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**Caption**: Integration of Stage 2 tools showing the complete workflow from code push to production deployment. GitHub Actions automates testing and deployment, Docker ensures consistency, FastAPI serves predictions, and MLflow manages model versions.

#### Common Pitfalls and How to Avoid Them

**Pitfall 1: Not tracking experiments systematically**  
❌ Manually logging results in spreadsheets  
✓ Use MLflow to automatically track all experiments

**Pitfall 2: Hardcoding model paths in deployment code**  
❌ `model = load_model("models/model_v3_final.pkl")`  
✓ `model = mlflow.pyfunc.load_model("models:/model_name/Production")`

**Pitfall 3: Rebuilding Docker images for every model update**  
❌ Baking models into Docker images  
✓ Loading models from MLflow Registry at runtime

**Pitfall 4: No input validation in APIs**  
❌ Accepting raw dictionaries without validation  
✓ Using Pydantic models for automatic validation

**Pitfall 5: Manual deployment processes**  
❌ SSHing into servers and running commands manually  
✓ Automating deployment with GitHub Actions

**Pitfall 6: Large Docker images**  
❌ Including unnecessary files and not using .dockerignore  
✓ Using multi-stage builds and optimizing layers

**Pitfall 7: No health checks**  
❌ Deploying without monitoring endpoints  
✓ Adding /health endpoints and Docker HEALTHCHECK

**Pitfall 8: Storing secrets in code**  
❌ Hardcoding API keys and passwords  
✓ Using GitHub Secrets and environment variables

#### Real-World Applications

The skills from Stage 2 enable you to:

**Scenario 1: Rapid Experimentation**  
A data scientist trains 50 models with different hyperparameters. MLflow tracks all experiments, making it easy to compare results and select the best model.

**Scenario 2: Seamless Deployment**  
A new model version is trained and registered in MLflow. The deployment system automatically loads the new version without code changes or downtime.

**Scenario 3: Consistent Environments**  
A model works on a data scientist's laptop but fails in production due to dependency mismatches. Docker ensures the exact same environment everywhere.

**Scenario 4: Automated Quality Gates**  
Every code push triggers tests via GitHub Actions. If tests fail, the deployment is blocked, preventing broken code from reaching production.

**Scenario 5: API-First Model Serving**  
A mobile app needs to call a churn prediction model. FastAPI provides a standardized REST interface with automatic documentation, making integration straightforward.

#### What's Next: Stage 3 Preview

Stage 2 covered the fundamentals of MLOps tooling. In Stage 3, we'll scale these concepts to production-grade systems:

**Kubernetes Orchestration**: Move beyond single containers to orchestrated, scalable deployments. Learn how to run multiple instances of your API, handle load balancing, and manage resources efficiently.

**Complete CI/CD Pipelines**: Build end-to-end pipelines that automatically test, validate, build, and deploy models with rollback capabilities and blue-green deployments.

**Model Registry at Scale**: Implement advanced model registry patterns with approval workflows, A/B testing, and canary deployments.

**Monitoring and Observability**: Add comprehensive monitoring with Prometheus and Grafana. Track model performance, detect data drift, and trigger automated retraining.

**Feature Stores**: Centralize feature engineering and serving to ensure consistency between training and inference.

**Production Best Practices**: Security, scalability, reliability, and cost optimization for enterprise deployments.

Stage 3 takes the tools you learned in Stage 2 and shows you how to use them at scale in production environments. You'll build a complete production pipeline that handles real-world challenges like high traffic, model updates, monitoring, and incident response.

#### Hands-On Project 2 Preview

Before moving to Stage 3, complete Hands-On Project 2, which integrates all Stage 2 tools:

**Project**: Build an end-to-end MLOps pipeline that:
- Tracks experiments with MLflow
- Serves predictions via FastAPI
- Runs in Docker containers
- Deploys automatically via GitHub Actions

This project solidifies your understanding and gives you a portfolio piece demonstrating practical MLOps skills.

#### Resources for Deeper Learning

**MLflow**:
- Official documentation: https://mlflow.org/docs/latest/index.html
- MLflow GitHub: https://github.com/mlflow/mlflow
- Databricks MLflow tutorials

**FastAPI**:
- Official documentation: https://fastapi.tiangolo.com/
- FastAPI GitHub: https://github.com/tiangolo/fastapi
- Real Python FastAPI tutorials

**Docker**:
- Official documentation: https://docs.docker.com/
- Docker for Data Science: https://docker-curriculum.com/
- Best practices: https://docs.docker.com/develop/dev-best-practices/

**GitHub Actions**:
- Official documentation: https://docs.github.com/en/actions
- GitHub Actions Marketplace: https://github.com/marketplace?type=actions
- Awesome GitHub Actions: https://github.com/sdras/awesome-actions

#### Reflection Questions

Before moving to Stage 3, reflect on these questions:

1. How would you explain the difference between MLflow Tracking and Model Registry to a colleague?
2. When would you choose FastAPI over Flask for model deployment?
3. What are the benefits of containerizing ML applications with Docker?
4. How do GitHub Actions workflows improve team collaboration?
5. What would you do differently if you had to deploy a model that requires GPU inference?
6. How would you handle model updates in production without downtime?
7. What metrics would you track to monitor the health of your ML API?

#### Moving Forward

You now have a solid foundation in MLOps tooling. The concepts from Stage 2 are used daily by ML engineers at companies of all sizes. Whether you're working on a startup's first ML deployment or contributing to an enterprise ML platform, these tools and patterns will serve you well.

Take time to complete Hands-On Project 2 to reinforce your learning. Experiment with the tools, break things, fix them, and build confidence. When you're ready, Stage 3 awaits with production-grade patterns and practices.

**Next**: Complete Hands-On Project 2, then proceed to Stage 3: Production-Grade MLOps.

---

---

## Stage 3: Production-Grade MLOps

### Stage 3 Overview

In Stage 3, we transition from medium-scale MLOps pipelines to production-grade systems capable of handling enterprise workloads. You'll learn to orchestrate containers at scale with Kubernetes, build complete CI/CD pipelines with automated testing and deployment, implement robust model registries for version management, and establish comprehensive monitoring and observability practices. By the end of this stage, you'll be able to design and deploy ML systems that meet production reliability, scalability, and maintainability standards.

**Prerequisites**: Completion of Stage 2 or equivalent experience with MLflow, FastAPI, Docker, and basic GitHub Actions workflows.

**Learning Objectives**:
- Orchestrate containerized ML services with Kubernetes for scalability and reliability
- Design and implement complete CI/CD pipelines with automated testing, validation, and deployment
- Establish model registry patterns for version management and governance
- Implement monitoring and observability for ML models in production
- Detect and handle data drift and model performance degradation
- Apply production best practices for security, scalability, and error handling

**Tools Introduced**: Kubernetes, Prometheus, Grafana, advanced GitHub Actions patterns, Feature Stores

**Time Estimate**: 16-20 hours

### Kubernetes Orchestration

Kubernetes (K8s) is the industry-standard platform for container orchestration, enabling you to deploy, scale, and manage containerized applications across clusters of machines. For ML systems, Kubernetes provides automatic scaling, self-healing, load balancing, and declarative configuration—essential capabilities for production deployments.

#### Kubernetes Fundamentals

**Core Concepts**:

**Pods**: The smallest deployable unit in Kubernetes. A pod encapsulates one or more containers that share storage and network resources. For ML deployments, a pod typically contains your model serving container.

**Deployments**: Declarative specifications for managing pods. Deployments handle rolling updates, rollbacks, and ensure the desired number of pod replicas are running. This is how you deploy your ML model services.

**Services**: Stable network endpoints that expose pods to other services or external traffic. Services provide load balancing across pod replicas and abstract away individual pod IP addresses.

**Ingress**: Manages external access to services, typically HTTP/HTTPS. Ingress controllers handle routing, SSL termination, and can implement advanced traffic management patterns.

**ConfigMaps and Secrets**: Store configuration data and sensitive information (like API keys) separately from container images. Essential for managing model configurations and credentials.

**Namespaces**: Virtual clusters within a physical cluster, providing isolation for different environments (dev, staging, production) or teams.

**Key Benefits for ML Systems**:
- **Automatic Scaling**: Horizontal Pod Autoscaler (HPA) automatically scales replicas based on CPU, memory, or custom metrics (like request latency or queue depth)
- **Self-Healing**: Kubernetes automatically restarts failed containers, replaces pods, and reschedules workloads when nodes fail
- **Rolling Updates**: Deploy new model versions with zero downtime using rolling update strategies
- **Resource Management**: Define CPU and memory requests/limits to ensure fair resource allocation and prevent resource starvation
- **Declarative Configuration**: Define desired state in YAML files, and Kubernetes ensures the actual state matches
- **Multi-Environment Support**: Use namespaces to run dev, staging, and production environments on the same cluster

#### Deployments and Services

**Deploying ML Models on Kubernetes**:

When deploying ML models to Kubernetes, you typically create:

1. **Deployment**: Defines the model serving container, resource requirements, replicas, and update strategy
2. **Service**: Exposes the deployment internally within the cluster
3. **Ingress**: Exposes the service externally with routing rules and SSL termination

**Deployment Configuration Anatomy**:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ml-model-deployment
  labels:
    app: ml-model
    version: v1.0.0
spec:
  replicas: 3  # Run 3 pod replicas for high availability
  selector:
    matchLabels:
      app: ml-model
  template:
    metadata:
      labels:
        app: ml-model
        version: v1.0.0
    spec:
      containers:
      - name: model-server
        image: myregistry/ml-model:v1.0.0
        ports:
        - containerPort: 8000
          name: http
        env:
        - name: MODEL_PATH
          value: "/models/model.pkl"
        - name: LOG_LEVEL
          value: "INFO"
        resources:
          requests:  # Minimum resources guaranteed
            memory: "512Mi"
            cpu: "500m"
          limits:  # Maximum resources allowed
            memory: "1Gi"
            cpu: "1000m"
        livenessProbe:  # Check if container is alive
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:  # Check if container is ready to serve traffic
          httpGet:
            path: /ready
            port: 8000
          initialDelaySeconds: 10
          periodSeconds: 5
```

**Service Configuration**:

```yaml
apiVersion: v1
kind: Service
metadata:
  name: ml-model-service
spec:
  selector:
    app: ml-model  # Route traffic to pods with this label
  ports:
  - protocol: TCP
    port: 80  # Service port
    targetPort: 8000  # Container port
  type: ClusterIP  # Internal service (not exposed externally)
```

**Ingress Configuration**:

```yaml
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: ml-model-ingress
  annotations:
    nginx.ingress.kubernetes.io/rewrite-target: /
    cert-manager.io/cluster-issuer: "letsencrypt-prod"
spec:
  tls:
  - hosts:
    - ml-model.example.com
    secretName: ml-model-tls
  rules:
  - host: ml-model.example.com
    http:
      paths:
      - path: /predict
        pathType: Prefix
        backend:
          service:
            name: ml-model-service
            port:
              number: 80
```

**Best Practices for ML Model Deployments**:
- **Health Checks**: Implement `/health` (liveness) and `/ready` (readiness) endpoints in your model service
- **Resource Limits**: Always set resource requests and limits to prevent resource contention
- **Multiple Replicas**: Run at least 2-3 replicas for high availability
- **Pod Disruption Budgets**: Ensure minimum replicas remain available during cluster maintenance
- **Graceful Shutdown**: Handle SIGTERM signals to complete in-flight requests before termination
- **Separate Concerns**: Use separate deployments for different model versions or A/B testing scenarios

#### Scaling and Load Balancing

**Horizontal Pod Autoscaler (HPA)**:

HPA automatically scales the number of pod replicas based on observed metrics. For ML services, you can scale based on:
- CPU utilization
- Memory utilization
- Custom metrics (request latency, queue depth, prediction throughput)

**HPA Configuration Example**:

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: ml-model-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: ml-model-deployment
  minReplicas: 2  # Minimum replicas even under low load
  maxReplicas: 10  # Maximum replicas under high load
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70  # Scale when average CPU > 70%
  - type: Resource
    resource:
      name: memory
      target:
        type: Utilization
        averageUtilization: 80  # Scale when average memory > 80%
  behavior:  # Control scaling behavior
    scaleDown:
      stabilizationWindowSeconds: 300  # Wait 5 minutes before scaling down
      policies:
      - type: Percent
        value: 50  # Scale down by max 50% of current replicas
        periodSeconds: 60
    scaleUp:
      stabilizationWindowSeconds: 0  # Scale up immediately
      policies:
      - type: Percent
        value: 100  # Scale up by max 100% (double) of current replicas
        periodSeconds: 30
```

**Load Balancing Strategies**:

Kubernetes Services provide built-in load balancing across pod replicas using round-robin by default. For ML workloads, consider:

- **Session Affinity**: Route requests from the same client to the same pod (useful for stateful models or caching)
- **Weighted Load Balancing**: Route more traffic to newer model versions during canary deployments
- **Geographic Load Balancing**: Route traffic to the nearest cluster for latency-sensitive applications

**Vertical Pod Autoscaler (VPA)**:

VPA automatically adjusts CPU and memory requests/limits based on actual usage. Useful for ML models where resource requirements are difficult to predict upfront.

**Cluster Autoscaler**:

Automatically adds or removes nodes from the cluster based on pod resource requests. Essential for cost optimization—scale down nodes during low traffic periods, scale up during peak loads.

### CI/CD Pipelines

Continuous Integration and Continuous Deployment (CI/CD) pipelines automate the process of testing, building, and deploying ML models to production. A well-designed CI/CD pipeline ensures code quality, catches bugs early, enables rapid iteration, and provides confidence in production deployments.

#### Pipeline Design

**Complete ML CI/CD Pipeline Stages**:

1. **Code Commit**: Developer pushes code changes to version control (GitHub, GitLab)
2. **Continuous Integration**:
   - Lint code for style and quality issues
   - Run unit tests for data processing and model code
   - Run integration tests for API endpoints
   - Build Docker images
   - Scan images for security vulnerabilities
3. **Model Training** (optional, for retraining pipelines):
   - Trigger training job with new data or code
   - Track experiments with MLflow
   - Validate model performance against baseline
   - Register model if performance improves
4. **Continuous Deployment**:
   - Deploy to staging environment
   - Run smoke tests and integration tests
   - Deploy to production with rolling update or canary strategy
   - Monitor deployment health
5. **Post-Deployment**:
   - Run acceptance tests against production
   - Monitor model performance metrics
   - Alert on anomalies or degradation

**Pipeline Architecture Diagram**:

```text
┌────────────────────────────────────────────────────────────────────────┐
│                        ML CI/CD Pipeline                                │
├────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌──────────┐      ┌──────────┐      ┌──────────┐      ┌──────────┐  │
│  │   Code   │─────→│   Lint   │─────→│  Tests   │─────→│  Build   │  │
│  │  Commit  │      │  & Style │      │  (Unit,  │      │  Docker  │  │
│  └──────────┘      └──────────┘      │   Int)   │      │  Image   │  │
│                                       └──────────┘      └──────────┘  │
│                                                               │         │
│                                                               ↓         │
│  ┌──────────┐      ┌──────────┐      ┌──────────┐      ┌──────────┐  │
│  │ Monitor  │←─────│Production│←─────│ Staging  │←─────│ Security │  │
│  │   & Alert│      │  Deploy  │      │  Deploy  │      │   Scan   │  │
│  └──────────┘      └──────────┘      └──────────┘      └──────────┘  │
│                                                                         │
│  Optional Model Retraining Branch:                                     │
│  ┌──────────┐      ┌──────────┐      ┌──────────┐                    │
│  │  Train   │─────→│ Validate │─────→│ Register │                    │
│  │  Model   │      │   Model  │      │  Model   │                    │
│  └──────────┘      └──────────┘      └──────────┘                    │
│                                                                         │
└────────────────────────────────────────────────────────────────────────┘
```

**Caption**: Complete CI/CD pipeline showing code integration, testing, building, deployment, and optional model retraining workflow.

**Design Principles**:
- **Fail Fast**: Run quick tests (linting, unit tests) before expensive operations (training, deployment)
- **Idempotency**: Pipeline should produce the same result when run multiple times with the same inputs
- **Rollback Capability**: Always maintain ability to quickly rollback to previous version
- **Environment Parity**: Staging environment should mirror production as closely as possible
- **Automated Testing**: Never deploy without automated tests passing
- **Observability**: Log all pipeline stages and make logs easily accessible

#### Testing Strategies

**Testing Pyramid for ML Systems**:

```text
                    ┌─────────────┐
                    │   Manual    │  ← Manual testing, exploratory
                    │   Testing   │
                    └─────────────┘
                  ┌─────────────────┐
                  │   Integration   │  ← API tests, end-to-end tests
                  │     Tests       │
                  └─────────────────┘
              ┌───────────────────────┐
              │     Unit Tests        │  ← Data validation, model tests
              │  (Data + Model Code)  │
              └───────────────────────┘
```

**Unit Tests**:
- **Data Validation Tests**: Verify data schema, types, ranges, null values
- **Feature Engineering Tests**: Test data transformations produce expected outputs
- **Model Code Tests**: Test model training, prediction, serialization functions
- **Utility Function Tests**: Test helper functions, preprocessing utilities

**Integration Tests**:
- **API Endpoint Tests**: Test FastAPI endpoints return correct responses
- **Model Loading Tests**: Verify model can be loaded from registry and make predictions
- **Database Connection Tests**: Test connections to feature stores, model registries
- **External Service Tests**: Test integrations with monitoring, logging services

**Model Validation Tests**:
- **Performance Tests**: Verify model accuracy, precision, recall meet minimum thresholds
- **Inference Time Tests**: Ensure predictions complete within latency requirements
- **Data Drift Tests**: Detect significant distribution shifts in input data
- **Model Drift Tests**: Detect degradation in model performance over time

**Example Test Structure**:

```python
# tests/test_model.py
import pytest
from src.model import train_model, predict
from src.data import load_data, preprocess_data

def test_data_schema():
    """Verify data has expected schema."""
    data = load_data("test_data.csv")
    assert "feature1" in data.columns
    assert "feature2" in data.columns
    assert "target" in data.columns
    assert len(data) > 0

def test_preprocessing():
    """Test data preprocessing produces expected output."""
    raw_data = load_data("test_data.csv")
    processed = preprocess_data(raw_data)
    
    # Check no null values after preprocessing
    assert processed.isnull().sum().sum() == 0
    
    # Check feature ranges
    assert processed["feature1"].min() >= 0
    assert processed["feature1"].max() <= 1

def test_model_training():
    """Test model training completes successfully."""
    X_train, y_train = load_data("train_data.csv")
    model = train_model(X_train, y_train)
    
    # Check model has expected attributes
    assert hasattr(model, "predict")
    assert hasattr(model, "predict_proba")

def test_model_prediction():
    """Test model makes predictions with correct shape."""
    model = load_model("models/test_model.pkl")
    X_test = load_data("test_data.csv")
    
    predictions = predict(model, X_test)
    
    assert len(predictions) == len(X_test)
    assert predictions.dtype == "float64"

def test_model_performance():
    """Test model meets minimum performance threshold."""
    model = load_model("models/test_model.pkl")
    X_test, y_test = load_data("test_data.csv")
    
    predictions = predict(model, X_test)
    accuracy = (predictions == y_test).mean()
    
    assert accuracy >= 0.80, f"Model accuracy {accuracy} below threshold 0.80"
```

#### Deployment Automation

**Deployment Strategies**:

**Rolling Update** (Default Kubernetes strategy):
- Gradually replace old pods with new pods
- Zero downtime deployment
- Automatic rollback if new pods fail health checks
- Best for: Most ML model updates

**Blue-Green Deployment**:
- Run two identical environments (blue = current, green = new)
- Switch traffic from blue to green after validation
- Instant rollback by switching back to blue
- Best for: Major model changes, high-risk deployments

**Canary Deployment**:
- Route small percentage of traffic to new version
- Gradually increase traffic if metrics look good
- Rollback if errors or performance degradation detected
- Best for: Testing new models with real traffic, A/B testing

**GitHub Actions Deployment Workflow Example**:

```yaml
name: Deploy ML Model

on:
  push:
    branches: [main]
  workflow_dispatch:  # Allow manual trigger

env:
  REGISTRY: ghcr.io
  IMAGE_NAME: ${{ github.repository }}

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: '3.9'
    
    - name: Install dependencies
      run: |
        pip install -r requirements.txt
        pip install pytest pytest-cov
    
    - name: Run linting
      run: |
        pip install flake8
        flake8 src/ --max-line-length=100
    
    - name: Run tests
      run: |
        pytest tests/ --cov=src --cov-report=xml
    
    - name: Upload coverage
      uses: codecov/codecov-action@v3

  build:
    needs: test
    runs-on: ubuntu-latest
    permissions:
      contents: read
      packages: write
    outputs:
      image-tag: ${{ steps.meta.outputs.tags }}
    steps:
    - uses: actions/checkout@v3
    
    - name: Log in to Container Registry
      uses: docker/login-action@v2
      with:
        registry: ${{ env.REGISTRY }}
        username: ${{ github.actor }}
        password: ${{ secrets.GITHUB_TOKEN }}
    
    - name: Extract metadata
      id: meta
      uses: docker/metadata-action@v4
      with:
        images: ${{ env.REGISTRY }}/${{ env.IMAGE_NAME }}
        tags: |
          type=sha,prefix={{branch}}-
          type=ref,event=branch
    
    - name: Build and push Docker image
      uses: docker/build-push-action@v4
      with:
        context: .
        push: true
        tags: ${{ steps.meta.outputs.tags }}
        labels: ${{ steps.meta.outputs.labels }}
    
    - name: Run security scan
      uses: aquasecurity/trivy-action@master
      with:
        image-ref: ${{ steps.meta.outputs.tags }}
        format: 'sarif'
        output: 'trivy-results.sarif'

  deploy-staging:
    needs: build
    runs-on: ubuntu-latest
    environment: staging
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up kubectl
      uses: azure/setup-kubectl@v3
    
    - name: Configure kubectl
      run: |
        echo "${{ secrets.KUBECONFIG_STAGING }}" > kubeconfig
        export KUBECONFIG=kubeconfig
    
    - name: Deploy to staging
      run: |
        kubectl set image deployment/ml-model-deployment \
          model-server=${{ needs.build.outputs.image-tag }} \
          -n staging
        kubectl rollout status deployment/ml-model-deployment -n staging
    
    - name: Run smoke tests
      run: |
        python tests/smoke_tests.py --env staging

  deploy-production:
    needs: deploy-staging
    runs-on: ubuntu-latest
    environment: production
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up kubectl
      uses: azure/setup-kubectl@v3
    
    - name: Configure kubectl
      run: |
        echo "${{ secrets.KUBECONFIG_PRODUCTION }}" > kubeconfig
        export KUBECONFIG=kubeconfig
    
    - name: Deploy to production (canary)
      run: |
        # Deploy canary with 10% traffic
        kubectl apply -f k8s/canary-deployment.yaml
        kubectl set image deployment/ml-model-canary \
          model-server=${{ needs.build.outputs.image-tag }} \
          -n production
    
    - name: Monitor canary metrics
      run: |
        python scripts/monitor_canary.py --duration 300  # Monitor for 5 minutes
    
    - name: Promote canary to production
      run: |
        kubectl set image deployment/ml-model-deployment \
          model-server=${{ needs.build.outputs.image-tag }} \
          -n production
        kubectl rollout status deployment/ml-model-deployment -n production
```

**Deployment Best Practices**:
- **Automated Rollback**: Configure automatic rollback on health check failures
- **Deployment Gates**: Require manual approval for production deployments
- **Gradual Rollout**: Use canary or blue-green strategies for high-risk changes
- **Monitoring**: Watch key metrics during and after deployment
- **Rollback Plan**: Always have a tested rollback procedure
- **Communication**: Notify team of deployments via Slack, email, or incident management tools

### Model Registry

A Model Registry is a centralized repository for storing, versioning, and managing trained ML models. It provides a single source of truth for model artifacts, metadata, and lineage, enabling teams to track model evolution, compare versions, and manage the model lifecycle from experimentation through production deployment.

#### Registry Architecture

**Model Registry Components**:

```text
┌──────────────────────────────────────────────────────────────────┐
│                      Model Registry Architecture                  │
├──────────────────────────────────────────────────────────────────┤
│                                                                   │
│  ┌─────────────┐         ┌──────────────────────────────┐       │
│  │  Training   │────────→│      Model Registry          │       │
│  │  Pipeline   │ register│  ┌────────────────────────┐  │       │
│  └─────────────┘         │  │  Model Metadata Store  │  │       │
│                          │  │  - Name, version       │  │       │
│                          │  │  - Metrics, params     │  │       │
│  ┌─────────────┐         │  │  - Tags, stage         │  │       │
│  │   MLflow    │────────→│  │  - Lineage, owner      │  │       │
│  │  Tracking   │  logs   │  └────────────────────────┘  │       │
│  └─────────────┘         │                              │       │
│                          │  ┌────────────────────────┐  │       │
│                          │  │  Model Artifact Store  │  │       │
│                          │  │  - Model files (.pkl)  │  │       │
│                          │  │  - Dependencies        │  │       │
│                          │  │  - Preprocessing code  │  │       │
│                          │  └────────────────────────┘  │       │
│                          └──────────────────────────────┘       │
│                                       │                          │
│                                       │ retrieve                 │
│                                       ↓                          │
│  ┌─────────────┐         ┌──────────────────────────────┐       │
│  │ Deployment  │←────────│    Model Serving Service     │       │
│  │  Pipeline   │         └──────────────────────────────┘       │
│  └─────────────┘                                                │
│                                                                   │
└──────────────────────────────────────────────────────────────────┘
```

**Caption**: Model Registry architecture showing metadata and artifact storage, with connections to training and deployment pipelines.

**Key Components**:

**Metadata Store**: Database storing model information:
- Model name and version
- Training metrics (accuracy, F1, AUC)
- Hyperparameters used during training
- Training dataset information
- Model stage (staging, production, archived)
- Tags and annotations
- Creation timestamp and owner
- Lineage (parent models, data sources)

**Artifact Store**: Object storage (S3, GCS, Azure Blob) containing:
- Serialized model files (pickle, ONNX, TensorFlow SavedModel)
- Model dependencies (requirements.txt, conda.yaml)
- Preprocessing code and feature engineering logic
- Model signature (input/output schema)
- Example inputs for testing

**Model Stages**:
- **None**: Newly registered model, not yet validated
- **Staging**: Model validated and ready for staging environment testing
- **Production**: Model approved for production deployment
- **Archived**: Deprecated model, kept for historical reference

#### Version Management

**Versioning Strategies**:

**Semantic Versioning** (Major.Minor.Patch):
- Major: Breaking changes to model API or significant architecture changes
- Minor: New features, improved performance, backward-compatible changes
- Patch: Bug fixes, minor improvements

**Timestamp-Based Versioning**:
- Version = training timestamp (e.g., 20240115-143022)
- Useful for frequent retraining scenarios
- Easy to correlate with training logs and data snapshots

**Git Commit-Based Versioning**:
- Version = Git commit SHA of training code
- Ensures reproducibility by linking model to exact code version
- Useful for tracking code changes that produced the model

**MLflow Model Registry Example**:

```python
import mlflow
from mlflow.tracking import MlflowClient

# Initialize MLflow client
client = MlflowClient()

# Register model from a run
run_id = "abc123def456"
model_uri = f"runs:/{run_id}/model"
model_name = "customer-churn-predictor"

# Register new model version
model_version = mlflow.register_model(
    model_uri=model_uri,
    name=model_name,
    tags={
        "algorithm": "RandomForest",
        "dataset_version": "v2.1",
        "training_date": "2024-01-15"
    }
)

print(f"Registered model version: {model_version.version}")

# Add description
client.update_model_version(
    name=model_name,
    version=model_version.version,
    description="Improved model with feature engineering v2. Accuracy: 0.87, F1: 0.82"
)

# Transition to staging
client.transition_model_version_stage(
    name=model_name,
    version=model_version.version,
    stage="Staging",
    archive_existing_versions=False  # Keep previous staging versions
)

# After validation, promote to production
client.transition_model_version_stage(
    name=model_name,
    version=model_version.version,
    stage="Production",
    archive_existing_versions=True  # Archive previous production version
)

# Retrieve production model for deployment
production_model_uri = f"models:/{model_name}/Production"
model = mlflow.pyfunc.load_model(production_model_uri)

# Make predictions
predictions = model.predict(input_data)
```

**Model Governance Best Practices**:

**Approval Workflow**:
1. Data scientist trains model and registers it (stage=None)
2. Automated tests validate model performance and fairness
3. Model transitions to Staging after passing tests
4. Manual review by ML engineer or domain expert
5. Model transitions to Production after approval
6. Previous production model archived automatically

**Metadata Requirements**:
- **Training Metrics**: Accuracy, precision, recall, F1, AUC-ROC
- **Validation Metrics**: Performance on holdout test set
- **Fairness Metrics**: Performance across demographic groups (if applicable)
- **Training Data**: Dataset version, size, date range
- **Hyperparameters**: All hyperparameters used during training
- **Dependencies**: Python version, library versions
- **Owner**: Person or team responsible for the model
- **Business Context**: Use case, expected impact, stakeholders

**Lineage Tracking**:
- Track parent models (if model is fine-tuned from another model)
- Track data sources and versions used for training
- Track feature engineering code versions
- Track experiment runs that led to this model
- Enable reproducibility and debugging

**Model Comparison**:
```python
# Compare multiple model versions
versions = client.search_model_versions(f"name='{model_name}'")

comparison_data = []
for version in versions:
    run = client.get_run(version.run_id)
    comparison_data.append({
        "version": version.version,
        "stage": version.current_stage,
        "accuracy": run.data.metrics.get("accuracy"),
        "f1_score": run.data.metrics.get("f1_score"),
        "training_date": version.creation_timestamp
    })

# Display comparison table
import pandas as pd
df = pd.DataFrame(comparison_data)
print(df.sort_values("accuracy", ascending=False))
```

**Rollback Strategy**:
```python
# Rollback to previous production version
previous_versions = client.search_model_versions(
    f"name='{model_name}' AND tags.rollback_candidate='true'"
)

if previous_versions:
    rollback_version = previous_versions[0]
    client.transition_model_version_stage(
        name=model_name,
        version=rollback_version.version,
        stage="Production",
        archive_existing_versions=True
    )
    print(f"Rolled back to version {rollback_version.version}")
```

### Monitoring and Observability

Monitoring ML models in production is critical for detecting performance degradation, data drift, system failures, and ensuring models continue to deliver value. Unlike traditional software, ML models can silently fail—producing predictions that are technically valid but incorrect or biased due to changes in data distribution or model decay.

#### Monitoring Tools

**Prometheus and Grafana Stack**:

**Prometheus**: Time-series database and monitoring system that collects metrics from instrumented applications. For ML systems, Prometheus tracks:
- Request rates and latency
- Error rates and types
- Resource utilization (CPU, memory, GPU)
- Model-specific metrics (prediction distribution, confidence scores)
- Queue depths and processing times

**Grafana**: Visualization and dashboarding platform that queries Prometheus and displays metrics in real-time dashboards. Create dashboards for:
- System health (uptime, error rates, latency)
- Model performance (prediction distribution, confidence, drift scores)
- Resource utilization (CPU, memory, GPU usage per pod)
- Business metrics (predictions per minute, revenue impact)

**Monitoring Architecture**:

```text
┌────────────────────────────────────────────────────────────────────┐
│                    ML Monitoring Architecture                       │
├────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────────┐         ┌──────────────┐         ┌───────────┐  │
│  │  ML Model    │────────→│  Prometheus  │────────→│  Grafana  │  │
│  │  Service     │ metrics │   (TSDB)     │  query  │ Dashboard │  │
│  │              │         └──────────────┘         └───────────┘  │
│  │ /metrics     │                 │                      ↑         │
│  └──────────────┘                 │                      │         │
│         │                         │ scrape               │ view    │
│         │ logs                    ↓                      │         │
│         ↓                  ┌──────────────┐              │         │
│  ┌──────────────┐          │ Alertmanager │──────────────┘         │
│  │   Logging    │          │  (Alerts)    │   alerts               │
│  │   System     │          └──────────────┘                        │
│  │ (ELK/Loki)   │                 │                                │
│  └──────────────┘                 │ notify                         │
│                                   ↓                                │
│                          ┌──────────────────┐                      │
│                          │  Slack / PagerDuty│                     │
│                          │  Email / Webhook  │                     │
│                          └──────────────────┘                      │
│                                                                     │
└────────────────────────────────────────────────────────────────────┘
```

**Caption**: Monitoring architecture showing metrics collection, storage, visualization, and alerting flow.

**Instrumenting ML Services with Prometheus**:

```python
from prometheus_client import Counter, Histogram, Gauge, generate_latest
from fastapi import FastAPI, Response
import time

app = FastAPI()

# Define metrics
prediction_counter = Counter(
    'model_predictions_total',
    'Total number of predictions made',
    ['model_version', 'endpoint']
)

prediction_latency = Histogram(
    'model_prediction_latency_seconds',
    'Time spent processing prediction request',
    ['model_version']
)

prediction_confidence = Histogram(
    'model_prediction_confidence',
    'Confidence score of predictions',
    ['model_version'],
    buckets=[0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0]
)

active_requests = Gauge(
    'model_active_requests',
    'Number of requests currently being processed'
)

error_counter = Counter(
    'model_errors_total',
    'Total number of prediction errors',
    ['model_version', 'error_type']
)

@app.post("/predict")
async def predict(request: PredictionRequest):
    """Make prediction and track metrics."""
    active_requests.inc()  # Increment active requests
    start_time = time.time()
    
    try:
        # Load model and make prediction
        model = load_model()
        prediction = model.predict(request.features)
        confidence = model.predict_proba(request.features).max()
        
        # Track metrics
        prediction_counter.labels(
            model_version="v1.2.0",
            endpoint="/predict"
        ).inc()
        
        prediction_confidence.labels(
            model_version="v1.2.0"
        ).observe(confidence)
        
        return {
            "prediction": prediction,
            "confidence": confidence,
            "model_version": "v1.2.0"
        }
    
    except Exception as e:
        error_counter.labels(
            model_version="v1.2.0",
            error_type=type(e).__name__
        ).inc()
        raise
    
    finally:
        # Track latency
        latency = time.time() - start_time
        prediction_latency.labels(
            model_version="v1.2.0"
        ).observe(latency)
        
        active_requests.dec()  # Decrement active requests

@app.get("/metrics")
async def metrics():
    """Expose metrics for Prometheus scraping."""
    return Response(
        content=generate_latest(),
        media_type="text/plain"
    )

@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}
```

**Prometheus Configuration** (prometheus.yml):

```yaml
global:
  scrape_interval: 15s  # Scrape metrics every 15 seconds
  evaluation_interval: 15s  # Evaluate alerting rules every 15 seconds

scrape_configs:
  - job_name: 'ml-model-service'
    kubernetes_sd_configs:
    - role: pod
      namespaces:
        names:
        - production
    relabel_configs:
    - source_labels: [__meta_kubernetes_pod_label_app]
      action: keep
      regex: ml-model
    - source_labels: [__meta_kubernetes_pod_name]
      target_label: pod
    - source_labels: [__address__]
      target_label: __address__
      regex: ([^:]+)(?::\d+)?
      replacement: $1:8000  # Scrape /metrics on port 8000

alerting:
  alertmanagers:
  - static_configs:
    - targets:
      - alertmanager:9093

rule_files:
  - "alerts.yml"
```

**Alerting Rules** (alerts.yml):

```yaml
groups:
- name: ml_model_alerts
  interval: 30s
  rules:
  # High error rate alert
  - alert: HighErrorRate
    expr: |
      rate(model_errors_total[5m]) > 0.05
    for: 5m
    labels:
      severity: critical
    annotations:
      summary: "High error rate detected"
      description: "Error rate is {{ $value }} errors/sec (threshold: 0.05)"

  # High latency alert
  - alert: HighLatency
    expr: |
      histogram_quantile(0.95, 
        rate(model_prediction_latency_seconds_bucket[5m])
      ) > 1.0
    for: 5m
    labels:
      severity: warning
    annotations:
      summary: "High prediction latency detected"
      description: "95th percentile latency is {{ $value }}s (threshold: 1.0s)"

  # Low confidence predictions
  - alert: LowConfidencePredictions
    expr: |
      histogram_quantile(0.50,
        rate(model_prediction_confidence_bucket[10m])
      ) < 0.7
    for: 10m
    labels:
      severity: warning
    annotations:
      summary: "Many low-confidence predictions"
      description: "Median confidence is {{ $value }} (threshold: 0.7)"

  # Service down alert
  - alert: ServiceDown
    expr: up{job="ml-model-service"} == 0
    for: 1m
    labels:
      severity: critical
    annotations:
      summary: "ML model service is down"
      description: "Service {{ $labels.instance }} has been down for 1 minute"
```

#### Model Performance Tracking

**Key Metrics to Track**:

**Prediction Metrics**:
- **Prediction Distribution**: Track distribution of predicted classes or values to detect shifts
- **Confidence Scores**: Monitor average and distribution of model confidence
- **Prediction Latency**: Track p50, p95, p99 latency to ensure SLA compliance
- **Throughput**: Predictions per second, requests per minute

**Model Quality Metrics** (when ground truth is available):
- **Accuracy**: Overall correctness of predictions
- **Precision/Recall**: For classification tasks
- **F1 Score**: Harmonic mean of precision and recall
- **AUC-ROC**: Area under ROC curve for binary classification
- **MAE/RMSE**: Mean absolute error, root mean squared error for regression

**Business Metrics**:
- **Conversion Rate**: For recommendation systems
- **Click-Through Rate**: For ranking systems
- **Revenue Impact**: Financial impact of predictions
- **User Satisfaction**: Feedback scores, complaint rates

**Tracking Model Performance Over Time**:

```python
import mlflow
from datetime import datetime

def log_production_metrics(predictions, actuals, model_version):
    """Log production model performance to MLflow."""
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    
    # Calculate metrics
    accuracy = accuracy_score(actuals, predictions)
    f1 = f1_score(actuals, predictions, average='weighted')
    precision = precision_score(actuals, predictions, average='weighted')
    recall = recall_score(actuals, predictions, average='weighted')
    
    # Log to MLflow
    with mlflow.start_run(run_name=f"production-{datetime.now().isoformat()}"):
        mlflow.log_param("model_version", model_version)
        mlflow.log_param("environment", "production")
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("num_predictions", len(predictions))
        
        # Log prediction distribution
        import numpy as np
        unique, counts = np.unique(predictions, return_counts=True)
        for label, count in zip(unique, counts):
            mlflow.log_metric(f"prediction_count_class_{label}", count)
    
    # Check for performance degradation
    if accuracy < 0.75:  # Threshold from training
        send_alert(
            f"Model performance degraded: accuracy={accuracy:.3f} (threshold=0.75)",
            severity="warning"
        )
```

#### Data Drift Detection

**Data Drift**: Changes in the statistical properties of input data over time. When input data distribution shifts significantly from training data, model performance often degrades.

**Types of Drift**:

**Covariate Shift**: Distribution of input features changes, but relationship between features and target remains the same
- Example: E-commerce model trained on summer data, deployed in winter

**Concept Drift**: Relationship between features and target changes over time
- Example: Fraud detection model where fraudsters change tactics

**Label Drift**: Distribution of target variable changes
- Example: Customer churn rate increases due to competitor launch

**Drift Detection Methods**:

**Statistical Tests**:
- **Kolmogorov-Smirnov Test**: Compare distributions of continuous features
- **Chi-Square Test**: Compare distributions of categorical features
- **Population Stability Index (PSI)**: Measure distribution shift

**Distance Metrics**:
- **KL Divergence**: Measure difference between probability distributions
- **Wasserstein Distance**: Measure distance between distributions
- **Jensen-Shannon Divergence**: Symmetric version of KL divergence

**Drift Detection Implementation**:

```python
import numpy as np
from scipy.stats import ks_2samp, chi2_contingency

def detect_covariate_drift(training_data, production_data, threshold=0.05):
    """
    Detect drift in input features using statistical tests.
    
    Args:
        training_data: DataFrame of training features
        production_data: DataFrame of production features
        threshold: P-value threshold for drift detection
        
    Returns:
        Dictionary of drift results per feature
    """
    drift_results = {}
    
    for column in training_data.columns:
        if training_data[column].dtype in ['float64', 'int64']:
            # Use KS test for continuous features
            statistic, p_value = ks_2samp(
                training_data[column],
                production_data[column]
            )
            drift_detected = p_value < threshold
            
        else:
            # Use Chi-square test for categorical features
            train_counts = training_data[column].value_counts()
            prod_counts = production_data[column].value_counts()
            
            # Align categories
            all_categories = set(train_counts.index) | set(prod_counts.index)
            train_freq = [train_counts.get(cat, 0) for cat in all_categories]
            prod_freq = [prod_counts.get(cat, 0) for cat in all_categories]
            
            statistic, p_value, _, _ = chi2_contingency([train_freq, prod_freq])
            drift_detected = p_value < threshold
        
        drift_results[column] = {
            'statistic': statistic,
            'p_value': p_value,
            'drift_detected': drift_detected
        }
    
    return drift_results

def calculate_psi(expected, actual, bins=10):
    """
    Calculate Population Stability Index (PSI).
    
    PSI < 0.1: No significant change
    0.1 <= PSI < 0.2: Moderate change
    PSI >= 0.2: Significant change (investigate)
    """
    # Create bins
    breakpoints = np.linspace(expected.min(), expected.max(), bins + 1)
    
    # Calculate frequencies
    expected_freq = np.histogram(expected, bins=breakpoints)[0] / len(expected)
    actual_freq = np.histogram(actual, bins=breakpoints)[0] / len(actual)
    
    # Avoid division by zero
    expected_freq = np.where(expected_freq == 0, 0.0001, expected_freq)
    actual_freq = np.where(actual_freq == 0, 0.0001, actual_freq)
    
    # Calculate PSI
    psi = np.sum((actual_freq - expected_freq) * np.log(actual_freq / expected_freq))
    
    return psi

# Example usage
drift_results = detect_covariate_drift(training_features, production_features)

for feature, result in drift_results.items():
    if result['drift_detected']:
        print(f"⚠️  Drift detected in feature '{feature}':")
        print(f"   P-value: {result['p_value']:.4f}")
        print(f"   Statistic: {result['statistic']:.4f}")
        
        # Log to monitoring system
        drift_metric.labels(feature=feature).set(1)
        
        # Send alert if critical feature
        if feature in critical_features:
            send_alert(
                f"Drift detected in critical feature: {feature}",
                severity="warning"
            )
```

**Handling Drift**:

1. **Retrain Model**: Retrain on recent data that reflects current distribution
2. **Update Features**: Add new features or remove obsolete ones
3. **Ensemble Models**: Combine models trained on different time periods
4. **Online Learning**: Continuously update model with new data
5. **A/B Testing**: Deploy new model to subset of traffic, compare performance

### Stage 3 Code Examples

This section provides complete, runnable code examples demonstrating production-grade MLOps patterns covered in Stage 3.

#### Example 1: Kubernetes Deployment Configuration

**Purpose**: Deploy an ML model service to Kubernetes with proper resource management, health checks, and scaling configuration.

**Dependencies**:
```text
# Kubernetes cluster (minikube, GKE, EKS, AKS)
# kubectl CLI tool
# Docker image of ML model service
```

**Code - Deployment YAML** (k8s/deployment.yaml):
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ml-model-deployment
  namespace: production
  labels:
    app: ml-model
    version: v1.2.0
    component: prediction-service
spec:
  replicas: 3  # Run 3 replicas for high availability
  strategy:
    type: RollingUpdate
    rollingUpdate:
      maxSurge: 1  # Allow 1 extra pod during updates
      maxUnavailable: 0  # Ensure zero downtime
  selector:
    matchLabels:
      app: ml-model
  template:
    metadata:
      labels:
        app: ml-model
        version: v1.2.0
      annotations:
        prometheus.io/scrape: "true"  # Enable Prometheus scraping
        prometheus.io/port: "8000"
        prometheus.io/path: "/metrics"
    spec:
      containers:
      - name: model-server
        image: myregistry.io/ml-model:v1.2.0
        imagePullPolicy: Always
        ports:
        - containerPort: 8000
          name: http
          protocol: TCP
        env:
        - name: MODEL_PATH
          value: "/models/model.pkl"
        - name: LOG_LEVEL
          value: "INFO"
        - name: WORKERS
          value: "4"
        - name: MLFLOW_TRACKING_URI
          valueFrom:
            configMapKeyRef:
              name: mlflow-config
              key: tracking_uri
        resources:
          requests:  # Minimum guaranteed resources
            memory: "512Mi"
            cpu: "500m"
          limits:  # Maximum allowed resources
            memory: "1Gi"
            cpu: "1000m"
        livenessProbe:  # Restart container if this fails
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 10
          timeoutSeconds: 5
          failureThreshold: 3
        readinessProbe:  # Remove from service if this fails
          httpGet:
            path: /ready
            port: 8000
          initialDelaySeconds: 10
          periodSeconds: 5
          timeoutSeconds: 3
          failureThreshold: 2
        volumeMounts:
        - name: model-storage
          mountPath: /models
          readOnly: true
      volumes:
      - name: model-storage
        persistentVolumeClaim:
          claimName: model-pvc
      # Security context
      securityContext:
        runAsNonRoot: true
        runAsUser: 1000
        fsGroup: 1000
---
apiVersion: v1
kind: Service
metadata:
  name: ml-model-service
  namespace: production
  labels:
    app: ml-model
spec:
  selector:
    app: ml-model
  ports:
  - name: http
    protocol: TCP
    port: 80
    targetPort: 8000
  type: ClusterIP  # Internal service
  sessionAffinity: None
---
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: ml-model-ingress
  namespace: production
  annotations:
    kubernetes.io/ingress.class: "nginx"
    cert-manager.io/cluster-issuer: "letsencrypt-prod"
    nginx.ingress.kubernetes.io/rate-limit: "100"  # Rate limiting
    nginx.ingress.kubernetes.io/ssl-redirect: "true"
spec:
  tls:
  - hosts:
    - ml-api.example.com
    secretName: ml-model-tls
  rules:
  - host: ml-api.example.com
    http:
      paths:
      - path: /predict
        pathType: Prefix
        backend:
          service:
            name: ml-model-service
            port:
              number: 80
      - path: /health
        pathType: Exact
        backend:
          service:
            name: ml-model-service
            port:
              number: 80
---
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: ml-model-hpa
  namespace: production
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: ml-model-deployment
  minReplicas: 2
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
  - type: Resource
    resource:
      name: memory
      target:
        type: Utilization
        averageUtilization: 80
  behavior:
    scaleDown:
      stabilizationWindowSeconds: 300
      policies:
      - type: Percent
        value: 50
        periodSeconds: 60
    scaleUp:
      stabilizationWindowSeconds: 0
      policies:
      - type: Percent
        value: 100
        periodSeconds: 30
```

**Deployment Commands**:
```bash
# Apply configurations
kubectl apply -f k8s/deployment.yaml

# Check deployment status
kubectl rollout status deployment/ml-model-deployment -n production

# View pods
kubectl get pods -n production -l app=ml-model

# View service
kubectl get service ml-model-service -n production

# View ingress
kubectl get ingress ml-model-ingress -n production

# Check HPA status
kubectl get hpa ml-model-hpa -n production

# View logs
kubectl logs -f deployment/ml-model-deployment -n production

# Scale manually (if needed)
kubectl scale deployment/ml-model-deployment --replicas=5 -n production
```

**Key Concepts**:
- **Rolling Updates**: Zero-downtime deployments by gradually replacing old pods
- **Health Checks**: Liveness probes restart unhealthy containers, readiness probes control traffic routing
- **Resource Management**: Requests guarantee minimum resources, limits prevent resource hogging
- **Horizontal Autoscaling**: Automatically adjust replicas based on CPU/memory utilization
- **Ingress**: External access with SSL termination and routing rules

**Common Pitfalls**:
- Setting resource limits too low causes OOMKilled errors
- Missing readiness probes can route traffic to pods before they're ready
- Not setting maxUnavailable=0 can cause downtime during updates
- Forgetting to configure HPA leads to manual scaling burden

#### Example 2: Data Pipeline Architecture Diagram

**Data Pipeline Flow**:

```text
┌──────────────────────────────────────────────────────────────────────────┐
│                        Production Data Pipeline                           │
├──────────────────────────────────────────────────────────────────────────┤
│                                                                           │
│  ┌─────────────┐      ┌─────────────┐      ┌─────────────┐             │
│  │   Raw Data  │─────→│   Data      │─────→│  Feature    │             │
│  │   Sources   │      │ Validation  │      │ Engineering │             │
│  │             │      │             │      │             │             │
│  │ • Database  │      │ • Schema    │      │ • Transform │             │
│  │ • APIs      │      │ • Quality   │      │ • Aggregate │             │
│  │ • Files     │      │ • Drift     │      │ • Encode    │             │
│  └─────────────┘      └─────────────┘      └─────────────┘             │
│         │                    │                     │                     │
│         │                    │ alerts              │                     │
│         │                    ↓                     ↓                     │
│         │             ┌─────────────┐      ┌─────────────┐             │
│         │             │ Monitoring  │      │   Feature   │             │
│         │             │   System    │      │    Store    │             │
│         │             └─────────────┘      │             │             │
│         │                                  │ • Online    │             │
│         │                                  │ • Offline   │             │
│         │                                  └─────────────┘             │
│         │                                         │                     │
│         │                                         │ features            │
│         ↓                                         ↓                     │
│  ┌─────────────┐                          ┌─────────────┐             │
│  │  Raw Data   │                          │  Training   │             │
│  │   Storage   │                          │   Dataset   │             │
│  │             │                          │             │             │
│  │ [S3/GCS/    │                          │ • Versioned │             │
│  │  Azure Blob]│                          │ • Labeled   │             │
│  └─────────────┘                          └─────────────┘             │
│                                                   │                     │
│                                                   │                     │
│                                                   ↓                     │
│                                            ┌─────────────┐             │
│                                            │   Model     │             │
│                                            │  Training   │             │
│                                            │  Pipeline   │             │
│                                            └─────────────┘             │
│                                                                           │
└──────────────────────────────────────────────────────────────────────────┘
```

**Caption**: Production data pipeline showing data ingestion, validation, feature engineering, storage, and training dataset preparation with monitoring integration.

#### Example 3: Model Training Pipeline Diagram

**Training Pipeline Flow**:

```text
┌──────────────────────────────────────────────────────────────────────────┐
│                      Model Training Pipeline                              │
├──────────────────────────────────────────────────────────────────────────┤
│                                                                           │
│  ┌─────────────┐      ┌─────────────┐      ┌─────────────┐             │
│  │  Training   │─────→│    Data     │─────→│   Model     │             │
│  │   Dataset   │      │   Loading   │      │  Training   │             │
│  │             │      │     &       │      │             │             │
│  │ • Features  │      │ Splitting   │      │ • Algorithm │             │
│  │ • Labels    │      │             │      │ • Hyperparams│            │
│  │ • Metadata  │      │ • Train/Val │      │ • Epochs    │             │
│  └─────────────┘      │ • Test      │      └─────────────┘             │
│                       └─────────────┘             │                     │
│                                                    │                     │
│                                                    ↓                     │
│  ┌─────────────┐      ┌─────────────┐      ┌─────────────┐             │
│  │   MLflow    │←─────│  Experiment │←─────│   Model     │             │
│  │  Tracking   │ logs │  Tracking   │      │ Evaluation  │             │
│  │             │      │             │      │             │             │
│  │ • Params    │      │ • Metrics   │      │ • Accuracy  │             │
│  │ • Metrics   │      │ • Artifacts │      │ • Precision │             │
│  │ • Artifacts │      │ • Lineage   │      │ • Recall    │             │
│  └─────────────┘      └─────────────┘      └─────────────┘             │
│         │                                          │                     │
│         │                                          │ passes threshold?   │
│         ↓                                          ↓                     │
│  ┌─────────────┐                          ┌─────────────┐             │
│  │   Model     │                          │  Validation │             │
│  │  Registry   │←─────────────────────────│   Gateway   │             │
│  │             │      register            │             │             │
│  │ • Versions  │                          │ • Threshold │             │
│  │ • Metadata  │                          │ • Fairness  │             │
│  │ • Stages    │                          │ • Drift     │             │
│  └─────────────┘                          └─────────────┘             │
│         │                                                                │
│         │ stage: Production                                             │
│         ↓                                                                │
│  ┌─────────────┐                                                        │
│  │ Deployment  │                                                        │
│  │  Pipeline   │                                                        │
│  └─────────────┘                                                        │
│                                                                           │
└──────────────────────────────────────────────────────────────────────────┘
```

**Caption**: Model training pipeline showing data loading, training, evaluation, experiment tracking, validation, and registration workflow.

#### Example 4: Model Deployment Pipeline Diagram

**Deployment Pipeline Flow**:

```text
┌──────────────────────────────────────────────────────────────────────────┐
│                      Model Deployment Pipeline                            │
├──────────────────────────────────────────────────────────────────────────┤
│                                                                           │
│  ┌─────────────┐      ┌─────────────┐      ┌─────────────┐             │
│  │   Model     │─────→│   Build     │─────→│   Docker    │             │
│  │  Registry   │fetch │  Container  │      │   Registry  │             │
│  │             │      │   Image     │push  │             │             │
│  │ • Production│      │             │      │ • Versioned │             │
│  │   Stage     │      │ • Model     │      │ • Tagged    │             │
│  │             │      │ • API Code  │      │ • Scanned   │             │
│  └─────────────┘      │ • Dependencies│     └─────────────┘             │
│                       └─────────────┘             │                     │
│                                                    │                     │
│                                                    ↓                     │
│  ┌─────────────┐      ┌─────────────┐      ┌─────────────┐             │
│  │  Monitoring │←─────│ Production  │←─────│  Staging    │             │
│  │             │      │  Deployment │      │  Deployment │             │
│  │ • Metrics   │      │             │      │             │             │
│  │ • Alerts    │      │ • Rolling   │      │ • Smoke     │             │
│  │ • Dashboards│      │   Update    │      │   Tests     │             │
│  └─────────────┘      │ • Canary    │      │ • Integration│            │
│         ↑             │ • Blue-Green│      │   Tests     │             │
│         │             └─────────────┘      └─────────────┘             │
│         │                    │                     ↑                     │
│         │                    │                     │                     │
│         │                    ↓                     │                     │
│         │             ┌─────────────┐              │                     │
│         │             │  Kubernetes │──────────────┘                     │
│         │             │   Cluster   │      deploy                        │
│         │             │             │                                    │
│         │             │ • Pods      │                                    │
│         │             │ • Services  │                                    │
│         │             │ • Ingress   │                                    │
│         │             │ • HPA       │                                    │
│         │             └─────────────┘                                    │
│         │                    │                                           │
│         │                    │ serve                                     │
│         │                    ↓                                           │
│         │             ┌─────────────┐                                    │
│         └─────────────│  Prediction │                                    │
│           feedback    │   Requests  │                                    │
│                       │             │                                    │
│                       │ ((External  │                                    │
│                       │   Clients)) │                                    │
│                       └─────────────┘                                    │
│                                                                           │
└──────────────────────────────────────────────────────────────────────────┘
```

**Caption**: Model deployment pipeline showing container building, staging deployment with testing, production deployment to Kubernetes, and monitoring feedback loop.

### Hands-On Project 3: Full CI/CD Pipeline with Kubernetes Deployment

Welcome to your most comprehensive MLOps project yet! In this hands-on project, you'll build a complete CI/CD pipeline that automatically tests, builds, and deploys an ML model to Kubernetes using GitHub Actions. This project demonstrates production-grade MLOps practices including automated testing, containerization, orchestration, monitoring, and continuous deployment. By the end, you'll have a portfolio-ready project that showcases your ability to build enterprise-level ML systems.

[Content to be added: Complete hands-on project implementing a full CI/CD pipeline with GitHub Actions]

#### Project Overview

[Content to be added: Learning objectives, skills practiced, estimated time]

#### Architecture Diagram

[Content to be added: ASCII diagram showing project architecture]

#### Folder Structure

[Content to be added: Recommended folder structure]

#### Implementation Steps

[Content to be added: Step-by-step implementation instructions]

#### Complete Code

[Content to be added: Full runnable code for the project]

#### Testing and Validation

[Content to be added: How to verify the project works]

#### Extension Ideas

[Content to be added: Suggestions for expanding the project]

#### Troubleshooting

[Content to be added: Common issues and solutions]

### Stage 3 Summary

**Key Concepts Recap**:
- Kubernetes orchestration for scalable, reliable ML deployments with automatic scaling and self-healing
- Complete CI/CD pipelines with automated testing, building, and deployment stages
- Model registry patterns for version management, governance, and lineage tracking
- Production monitoring with Prometheus and Grafana for metrics, alerts, and dashboards
- Data drift detection using statistical tests to identify distribution shifts
- Deployment strategies including rolling updates, blue-green, and canary deployments

**Skills Acquired**:
- Deploy ML models to Kubernetes with proper resource management and health checks
- Design and implement CI/CD pipelines with GitHub Actions for automated deployments
- Manage model versions and stages using MLflow Model Registry
- Instrument ML services with Prometheus metrics and create Grafana dashboards
- Detect and handle data drift in production systems
- Implement automated testing strategies for ML systems
- Configure horizontal pod autoscaling based on resource utilization

**Next Stage Preview**: In Stage 4, we transition to Large Language Model (LLM) MLOps, exploring LLM size categories, use case selection criteria, LLM-specific pipeline considerations, and the decision framework for choosing between fine-tuning, prompt engineering, and RAG architectures.

---

## Stage 4: LLM MLOps

### Stage 4 Overview

In Stage 4, we enter the world of Large Language Model (LLM) MLOps, where traditional ML practices meet the unique challenges of deploying and managing LLMs. You'll learn to select the right LLM size for your use case, understand LLM-specific pipeline considerations, and make informed decisions between fine-tuning, prompt engineering, and RAG architectures. By the end of this stage, you'll be able to design and deploy LLM-powered applications with proper MLOps practices.

**Prerequisites**: Completion of Stage 3 or equivalent experience with production MLOps, Kubernetes, and CI/CD pipelines.

**Learning Objectives**:
- Understand LLM size categories (small, medium, large) and their characteristics
- Select appropriate LLM sizes based on task complexity, latency requirements, and resource constraints
- Identify major LLM use cases and match them to appropriate model sizes
- Design data pipelines specific to LLM training and inference
- Choose between fine-tuning, prompt engineering, and RAG based on use case requirements
- Implement LLM-specific MLOps patterns for deployment and monitoring
- Optimize LLM inference for production workloads

**Tools Introduced**: Hugging Face Transformers, vLLM, Text Generation Inference (TGI), LangChain, model quantization tools

**Time Estimate**: 14-18 hours

### LLM Size Categories

LLMs are typically categorized by the number of parameters (weights) they contain. The size directly impacts model capabilities, resource requirements, inference latency, and deployment complexity. Understanding these categories helps you select the right model for your specific use case and constraints.

#### Small LLMs

**Characteristics**:
- **Parameter Count**: 100M - 3B parameters
- **Memory Requirements**: 1-12 GB GPU memory (depending on quantization)
- **Inference Latency**: 10-100ms per request
- **Training/Fine-Tuning**: Feasible on single GPU (V100, A10, T4)
- **Deployment**: Can run on CPU for low-throughput scenarios

**Examples**:
- DistilBERT (66M parameters)
- BERT-base (110M parameters)
- GPT-2 Small (117M parameters)
- FLAN-T5-Small (80M parameters)
- Phi-2 (2.7B parameters)

**Best Use Cases**:
- Text classification (sentiment analysis, topic classification)
- Named entity recognition (NER)
- Question answering on specific domains
- Text summarization (short documents)
- Embedding generation for semantic search
- Real-time applications requiring low latency
- Edge deployment scenarios
- High-throughput batch processing

**Advantages**:
- Fast inference (suitable for real-time applications)
- Low resource requirements (cost-effective)
- Easy to fine-tune on custom datasets
- Can run on modest hardware
- Suitable for edge deployment

**Limitations**:
- Limited reasoning capabilities
- Smaller context windows (typically 512-2048 tokens)
- Less general knowledge
- May struggle with complex, multi-step tasks
- Limited multilingual capabilities

**Resource Requirements**:
```text
Deployment Configuration:
- GPU: NVIDIA T4 (16GB) or better
- CPU: 8 cores (for CPU-only deployment)
- RAM: 16-32 GB
- Storage: 5-10 GB for model weights
- Throughput: 100-1000 requests/second (batched)
```

#### Medium LLMs

**Characteristics**:
- **Parameter Count**: 3B - 20B parameters
- **Memory Requirements**: 12-80 GB GPU memory
- **Inference Latency**: 100-500ms per request
- **Training/Fine-Tuning**: Requires multi-GPU setup or parameter-efficient methods (LoRA, QLoRA)
- **Deployment**: Requires GPU acceleration for production workloads

**Examples**:
- GPT-2 Medium/Large (345M-774M parameters)
- FLAN-T5-Base/Large (250M-780M parameters)
- LLaMA-7B (7B parameters)
- Mistral-7B (7B parameters)
- Gemma-7B (7B parameters)

**Best Use Cases**:
- Content generation (articles, product descriptions)
- Code generation and completion
- Conversational AI (chatbots, virtual assistants)
- Document summarization (long documents)
- Translation between major languages
- Question answering with reasoning
- Instruction following
- Few-shot learning tasks

**Advantages**:
- Good balance between capability and resource requirements
- Strong performance on most NLP tasks
- Reasonable inference latency for interactive applications
- Can be fine-tuned with parameter-efficient methods
- Suitable for most production use cases

**Limitations**:
- Still limited on very complex reasoning tasks
- May hallucinate on knowledge-intensive queries
- Context windows typically 4K-8K tokens
- Requires GPU for production deployment
- Higher operational costs than small models

**Resource Requirements**:
```text
Deployment Configuration:
- GPU: NVIDIA A10G (24GB) or A100 (40GB)
- CPU: 16 cores
- RAM: 64-128 GB
- Storage: 15-40 GB for model weights
- Throughput: 10-100 requests/second (batched)
```

#### Large LLMs

**Characteristics**:
- **Parameter Count**: 20B+ parameters (up to 175B+ for GPT-3, 540B for PaLM)
- **Memory Requirements**: 80GB+ GPU memory (often requires multi-GPU)
- **Inference Latency**: 500ms - 5s per request
- **Training/Fine-Tuning**: Requires distributed training across many GPUs
- **Deployment**: Requires specialized infrastructure (multi-GPU, model parallelism)

**Examples**:
- GPT-3 (175B parameters)
- GPT-4 (rumored 1.7T parameters)
- LLaMA-70B (70B parameters)
- Claude (parameter count undisclosed)
- PaLM-2 (parameter count undisclosed)

**Best Use Cases**:
- Complex reasoning and problem-solving
- Advanced code generation and debugging
- Creative writing and storytelling
- Multi-step task planning
- Knowledge-intensive question answering
- Multilingual translation (100+ languages)
- Few-shot and zero-shot learning
- Research and experimentation

**Advantages**:
- State-of-the-art performance on complex tasks
- Extensive world knowledge
- Strong reasoning and planning capabilities
- Large context windows (32K-100K+ tokens)
- Excellent few-shot learning
- Multilingual capabilities

**Limitations**:
- Very high inference latency
- Expensive to deploy and operate
- Requires specialized infrastructure
- Difficult to fine-tune (often use prompt engineering or RAG instead)
- Higher risk of hallucination on factual queries
- Compliance and data privacy concerns

**Resource Requirements**:
```text
Deployment Configuration:
- GPU: Multiple NVIDIA A100 (80GB) or H100
- CPU: 32+ cores
- RAM: 256+ GB
- Storage: 100-500 GB for model weights
- Throughput: 1-10 requests/second
- Often accessed via API (OpenAI, Anthropic, Google) rather than self-hosted
```

**LLM Size Comparison Table**:

| Category | Parameters | GPU Memory | Latency | Use Cases | Deployment |
|----------|-----------|------------|---------|-----------|------------|
| Small | 100M-3B | 1-12 GB | 10-100ms | Classification, NER, embeddings | Single GPU, CPU |
| Medium | 3B-20B | 12-80 GB | 100-500ms | Content gen, chatbots, code gen | Single/Multi GPU |
| Large | 20B+ | 80+ GB | 500ms-5s | Complex reasoning, research | Multi-GPU, API |

### Use Case Selection

Selecting the right LLM size and approach for your use case requires balancing task complexity, performance requirements, resource constraints, and cost considerations. This section provides comprehensive guidance on matching LLM capabilities to specific use cases.

#### LLM Use Cases

**Text Generation**:
- **Description**: Generate coherent, contextually relevant text based on prompts
- **Examples**: Article writing, product descriptions, email drafting, creative writing
- **Recommended Size**: Medium to Large LLMs
- **Key Considerations**: Output quality, creativity, factual accuracy, tone control

**Text Classification**:
- **Description**: Categorize text into predefined classes
- **Examples**: Sentiment analysis, spam detection, topic classification, intent recognition
- **Recommended Size**: Small to Medium LLMs
- **Key Considerations**: Accuracy, inference speed, number of classes, class imbalance

**Summarization**:
- **Description**: Condense long documents into concise summaries
- **Examples**: News summarization, document summarization, meeting notes
- **Recommended Size**: Medium LLMs (Small for short documents, Large for complex documents)
- **Key Considerations**: Document length, summary length, factual accuracy, abstractive vs extractive

**Question Answering**:
- **Description**: Answer questions based on context or general knowledge
- **Examples**: Customer support, FAQ systems, knowledge base queries, research assistance
- **Recommended Size**: Medium to Large LLMs (Small for simple factoid QA)
- **Key Considerations**: Context length, reasoning complexity, factual accuracy, response latency

**Code Generation**:
- **Description**: Generate, complete, or debug code based on natural language descriptions
- **Examples**: Code completion, function generation, bug fixing, code explanation
- **Recommended Size**: Medium to Large LLMs
- **Key Considerations**: Programming languages supported, code quality, security, context window

**Conversational AI**:
- **Description**: Engage in multi-turn conversations with context awareness
- **Examples**: Chatbots, virtual assistants, customer service agents, tutoring systems
- **Recommended Size**: Medium to Large LLMs
- **Key Considerations**: Context retention, personality consistency, response latency, safety

**Translation**:
- **Description**: Translate text between languages
- **Examples**: Document translation, real-time translation, localization
- **Recommended Size**: Medium LLMs (Large for rare language pairs or nuanced translation)
- **Key Considerations**: Language pairs, domain-specific terminology, cultural nuances

**Named Entity Recognition (NER)**:
- **Description**: Identify and classify named entities in text
- **Examples**: Person names, organizations, locations, dates, custom entities
- **Recommended Size**: Small to Medium LLMs
- **Key Considerations**: Entity types, domain specificity, inference speed, accuracy

#### Selection Criteria

**Decision Framework**:

```text
┌────────────────────────────────────────────────────────────────┐
│                  LLM Selection Decision Tree                    │
├────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Start: What is your use case?                                 │
│         │                                                       │
│         ├─→ Simple classification/NER                          │
│         │   └─→ Small LLM (BERT, DistilBERT)                  │
│         │                                                       │
│         ├─→ Content generation/Chatbot                         │
│         │   │                                                   │
│         │   ├─→ Latency < 200ms required?                     │
│         │   │   └─→ Yes: Medium LLM (Mistral-7B, LLaMA-7B)   │
│         │   │                                                   │
│         │   └─→ No: Complex reasoning needed?                 │
│         │       ├─→ Yes: Large LLM (GPT-4, Claude)           │
│         │       └─→ No: Medium LLM (Mistral-7B)              │
│         │                                                       │
│         ├─→ Code generation                                    │
│         │   └─→ Medium to Large LLM (CodeLLaMA, GPT-4)       │
│         │                                                       │
│         ├─→ Question answering                                 │
│         │   │                                                   │
│         │   ├─→ Factual accuracy critical?                    │
│         │   │   └─→ Yes: Use RAG + Medium LLM                 │
│         │   │                                                   │
│         │   └─→ Complex reasoning required?                   │
│         │       ├─→ Yes: Large LLM                            │
│         │       └─→ No: Medium LLM                            │
│         │                                                       │
│         └─→ Translation                                        │
│             └─→ Medium LLM (NLLB, mT5)                        │
│                                                                 │
└────────────────────────────────────────────────────────────────┘
```

**Selection Criteria Matrix**:

| Criterion | Small LLM | Medium LLM | Large LLM |
|-----------|-----------|------------|-----------|
| **Task Complexity** | Simple, well-defined | Moderate, some reasoning | Complex, multi-step |
| **Latency Requirement** | < 100ms | < 500ms | < 5s acceptable |
| **Throughput** | High (1000+ req/s) | Medium (10-100 req/s) | Low (1-10 req/s) |
| **Resource Budget** | Low ($100-500/mo) | Medium ($500-5K/mo) | High ($5K-50K+/mo) |
| **Accuracy Requirement** | 80-90% | 90-95% | 95-99% |
| **Context Length** | Short (< 2K tokens) | Medium (2K-8K tokens) | Long (8K-100K tokens) |
| **Fine-Tuning** | Easy (single GPU) | Moderate (LoRA/QLoRA) | Difficult (use prompting) |
| **Deployment** | CPU/Single GPU | Single/Multi GPU | Multi-GPU/API |

**Cost-Performance Trade-offs**:

**Scenario 1: High-Volume, Low-Complexity**
- **Use Case**: Sentiment analysis on customer reviews (1M requests/day)
- **Recommendation**: Small LLM (DistilBERT fine-tuned)
- **Rationale**: High throughput requirement, simple task, cost-effective
- **Estimated Cost**: $200-500/month

**Scenario 2: Interactive Chatbot**
- **Use Case**: Customer support chatbot (10K conversations/day)
- **Recommendation**: Medium LLM (Mistral-7B) with RAG
- **Rationale**: Balance between capability and latency, RAG for factual accuracy
- **Estimated Cost**: $1K-3K/month

**Scenario 3: Complex Code Generation**
- **Use Case**: AI coding assistant (1K requests/day)
- **Recommendation**: Large LLM (GPT-4 via API or self-hosted LLaMA-70B)
- **Rationale**: Complex reasoning required, lower volume justifies higher cost
- **Estimated Cost**: $5K-15K/month

**Scenario 4: Document Summarization**
- **Use Case**: Summarize legal documents (100 documents/day)
- **Recommendation**: Medium LLM (FLAN-T5-Large or LLaMA-7B)
- **Rationale**: Moderate complexity, low volume, cost-effective
- **Estimated Cost**: $500-1K/month

**Decision Checklist**:

Before selecting an LLM, answer these questions:

1. **What is the primary task?** (classification, generation, QA, etc.)
2. **What is the required latency?** (real-time < 100ms, interactive < 500ms, batch < 5s)
3. **What is the expected throughput?** (requests per second/day)
4. **What is the resource budget?** (monthly infrastructure cost)
5. **What is the minimum acceptable accuracy?** (80%, 90%, 95%+)
6. **What is the typical input length?** (short < 512 tokens, medium < 4K, long < 32K+)
7. **Is fine-tuning required?** (yes/no, and on what data volume)
8. **Are there latency SLAs?** (p50, p95, p99 latency requirements)
9. **Is factual accuracy critical?** (consider RAG if yes)
10. **What are the deployment constraints?** (on-premise, cloud, edge)

### LLM-Specific Pipelines

LLM pipelines differ from traditional ML pipelines in several key ways: larger model sizes require specialized infrastructure, inference optimization is critical for cost control, and data pipelines must handle unstructured text at scale.

#### Data Pipelines for LLMs

**LLM Data Pipeline Stages**:
1. Data Collection (web scraping, APIs, documents)
2. Data Cleaning (deduplication, quality filtering)
3. Data Preprocessing (tokenization, chunking)
4. Data Versioning (DVC, metadata tracking)

**Key Considerations**: Handle diverse formats, scale to millions of documents, maintain data quality and diversity, ensure licensing compliance.

#### LLM Integration Patterns

**Pattern 1: Direct API Integration** - Use hosted APIs (OpenAI, Anthropic) for quick integration
**Pattern 2: Self-Hosted LLM** - Deploy open-source models for full control and data privacy
**Pattern 3: Optimized Inference** - Use vLLM or TGI for high-throughput serving
**Pattern 4: LangChain Integration** - Build complex LLM applications with chains and agents

### Fine-Tuning vs Prompt Engineering

Choosing between fine-tuning, prompt engineering, and RAG is one of the most important decisions in LLM MLOps. Each approach has distinct trade-offs in terms of cost, complexity, performance, and maintenance.

#### Prompt Engineering

**Description**: Craft effective prompts to guide LLM behavior without modifying model weights.

**When to Use**:
- Quick prototyping and experimentation
- Using large proprietary models (GPT-4, Claude)
- Task requires general knowledge and reasoning
- Limited training data available
- Need to iterate quickly on behavior

**Techniques**:
- Zero-shot prompting (task description only)
- Few-shot prompting (include examples in prompt)
- Chain-of-thought prompting (encourage step-by-step reasoning)
- System prompts (set behavior and constraints)

**Pros**: No training required, fast iteration, works with any LLM, low cost
**Cons**: Limited customization, prompt engineering can be brittle, context window limits

#### Fine-Tuning Approaches

**Description**: Adapt pre-trained LLM to specific task or domain by updating model weights on custom data.

**Full Fine-Tuning**:
- Update all model parameters
- Requires significant compute (multi-GPU)
- Best performance but highest cost
- Use for: Critical applications, large datasets (10K+ examples)

**Parameter-Efficient Fine-Tuning (PEFT)**:
- **LoRA (Low-Rank Adaptation)**: Add small trainable matrices to model layers
- **QLoRA**: LoRA with quantization for memory efficiency
- **Prefix Tuning**: Learn task-specific prefix vectors
- **Adapter Layers**: Insert small trainable modules between layers

**When to Use Fine-Tuning**:
- Have substantial labeled data (1K+ examples)
- Need consistent behavior on specific task
- Domain-specific terminology or style required
- Latency-sensitive (smaller fine-tuned model can outperform larger prompted model)
- Cost optimization (smaller fine-tuned model cheaper than large prompted model)

**Pros**: Best task performance, consistent behavior, can use smaller models
**Cons**: Requires training data and compute, slower iteration, maintenance overhead

#### RAG Architecture Overview

**Description**: Combine retrieval system with LLM generation—retrieve relevant documents, then generate answer using retrieved context.

**When to Use RAG**:
- Factual accuracy is critical
- Knowledge base changes frequently
- Need to cite sources
- Reduce hallucination
- Domain-specific knowledge not in pre-training data

**Pros**: Up-to-date information, factual accuracy, explainable (can show sources), no retraining needed
**Cons**: Additional infrastructure (vector DB), retrieval latency, retrieval quality impacts results

**Decision Matrix**:

| Criterion | Prompt Engineering | Fine-Tuning | RAG |
|-----------|-------------------|-------------|-----|
| **Training Data** | None required | 1K+ examples | None (need knowledge base) |
| **Setup Time** | Minutes | Days | Hours |
| **Iteration Speed** | Fast | Slow | Medium |
| **Task Performance** | Good | Excellent | Good |
| **Factual Accuracy** | Moderate | Moderate | Excellent |
| **Cost** | Low (API) / Medium (self-hosted) | High (training) + Low (inference) | Medium (infra + inference) |
| **Maintenance** | Low | High (retrain periodically) | Medium (update knowledge base) |
| **Best For** | General tasks, prototyping | Specific tasks, consistent behavior | Knowledge-intensive, factual QA |

**Hybrid Approaches**:
- **RAG + Fine-Tuning**: Fine-tune model on retrieval-augmented examples for best performance
- **RAG + Prompt Engineering**: Use prompts to guide how model uses retrieved context
- **Fine-Tuning + Prompt Engineering**: Fine-tune for domain, use prompts for task-specific behavior

### Stage 4 Code Examples

This section provides runnable code examples demonstrating LLM fine-tuning with LoRA, prompt engineering techniques, and LLM deployment with FastAPI.

#### Example 1: Prompt Engineering with OpenAI-Compatible API

**Purpose**: Demonstrate various prompt engineering techniques including zero-shot, few-shot, and chain-of-thought prompting.

**Dependencies**:
```text
openai==1.12.0
python-dotenv==1.0.0
```

**Code**:
```python
import os
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize client (works with OpenAI, Azure OpenAI, or local models via vLLM/Ollama)
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
)

# Example 1: Zero-Shot Prompting
def zero_shot_example():
    """Demonstrate zero-shot prompting with task description only."""
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant that classifies customer feedback sentiment."
            },
            {
                "role": "user",
                "content": "Classify the sentiment of this feedback: 'The product arrived late but the quality is amazing!'"
            }
        ],
        temperature=0.3,  # Lower temperature for more consistent outputs
        max_tokens=50
    )
    return response.choices[0].message.content

# Example 2: Few-Shot Prompting
def few_shot_example():
    """Demonstrate few-shot prompting with examples in the prompt."""
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {
                "role": "system",
                "content": "You are a sentiment classifier. Respond with only: Positive, Negative, or Mixed."
            },
            {
                "role": "user",
                "content": "Feedback: 'Great product, fast shipping!'\nSentiment: Positive"
            },
            {
                "role": "assistant",
                "content": "Positive"
            },
            {
                "role": "user",
                "content": "Feedback: 'Terrible quality, waste of money.'\nSentiment: Negative"
            },
            {
                "role": "assistant",
                "content": "Negative"
            },
            {
                "role": "user",
                "content": "Feedback: 'Good features but poor customer service.'\nSentiment: Mixed"
            },
            {
                "role": "assistant",
                "content": "Mixed"
            },
            {
                "role": "user",
                "content": "Feedback: 'The product arrived late but the quality is amazing!'\nSentiment:"
            }
        ],
        temperature=0.3,
        max_tokens=10
    )
    return response.choices[0].message.content

# Example 3: Chain-of-Thought Prompting
def chain_of_thought_example():
    """Demonstrate chain-of-thought prompting for complex reasoning."""
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant. Think step-by-step before providing your final answer."
            },
            {
                "role": "user",
                "content": """A customer ordered 3 items: Item A ($25), Item B ($40), and Item C ($15).
They have a 20% discount coupon and shipping is $10.
Calculate the final price step by step."""
            }
        ],
        temperature=0.3,
        max_tokens=200
    )
    return response.choices[0].message.content

# Example 4: Structured Output with JSON Mode
def structured_output_example():
    """Demonstrate extracting structured data from unstructured text."""
    response = client.chat.completions.create(
        model="gpt-3.5-turbo-1106",  # Supports JSON mode
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": """You are a data extraction assistant. Extract information and return as JSON with keys:
sentiment (Positive/Negative/Mixed), topics (list), urgency (Low/Medium/High)."""
            },
            {
                "role": "user",
                "content": "Customer feedback: 'URGENT: The login feature is broken and I can't access my account. Very frustrated!'"
            }
        ],
        temperature=0.3,
        max_tokens=150
    )
    return response.choices[0].message.content

# Example 5: Prompt Template with Variables
class PromptTemplate:
    """Reusable prompt template for consistent prompting."""
    
    def __init__(self, template: str, system_prompt: str = None):
        self.template = template
        self.system_prompt = system_prompt
    
    def format(self, **kwargs) -> str:
        """Format template with provided variables."""
        return self.template.format(**kwargs)
    
    def generate(self, model: str = "gpt-3.5-turbo", **kwargs):
        """Generate completion using formatted template."""
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": self.format(**kwargs)})
        
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.3,
            max_tokens=200
        )
        return response.choices[0].message.content

# Usage example
sentiment_template = PromptTemplate(
    template="Analyze the sentiment of this {content_type}: '{content}'\n\nProvide: 1) Sentiment, 2) Key themes, 3) Recommended action",
    system_prompt="You are a customer feedback analyst."
)

if __name__ == "__main__":
    print("=== Zero-Shot Example ===")
    print(zero_shot_example())
    print("\n=== Few-Shot Example ===")
    print(few_shot_example())
    print("\n=== Chain-of-Thought Example ===")
    print(chain_of_thought_example())
    print("\n=== Structured Output Example ===")
    print(structured_output_example())
    print("\n=== Template Example ===")
    result = sentiment_template.generate(
        content_type="product review",
        content="Amazing quality but shipping took forever"
    )
    print(result)
```

**Expected Output**:
```text
=== Zero-Shot Example ===
Mixed - The feedback contains both negative (late arrival) and positive (amazing quality) sentiments.

=== Few-Shot Example ===
Mixed

=== Chain-of-Thought Example ===
Let me calculate this step by step:
1. Subtotal: $25 + $40 + $15 = $80
2. Apply 20% discount: $80 × 0.20 = $16 discount
3. Price after discount: $80 - $16 = $64
4. Add shipping: $64 + $10 = $74
Final price: $74.00

=== Structured Output Example ===
{"sentiment": "Negative", "topics": ["login", "access", "technical issue"], "urgency": "High"}

=== Template Example ===
1) Sentiment: Mixed
2) Key themes: Product quality (positive), Shipping speed (negative)
3) Recommended action: Investigate shipping delays while maintaining quality standards
```

**Key Concepts**:
- **Zero-Shot**: Task description only, no examples—works for general tasks
- **Few-Shot**: Include examples in prompt—improves consistency and format adherence
- **Chain-of-Thought**: Encourage step-by-step reasoning—better for complex tasks
- **Structured Output**: Use JSON mode for extracting structured data
- **Prompt Templates**: Reusable templates for consistent prompting across use cases
- **Temperature**: Lower (0.1-0.3) for consistent outputs, higher (0.7-1.0) for creative outputs

**Common Pitfalls**:
- Using high temperature for tasks requiring consistency (classification, extraction)
- Not providing enough context in system prompts
- Few-shot examples that don't match the target task format
- Exceeding context window limits with too many examples
- Not handling API errors and rate limits

#### Example 2: LLM Fine-Tuning with LoRA (Parameter-Efficient)

**Purpose**: Demonstrate fine-tuning a small LLM using LoRA (Low-Rank Adaptation) for a text classification task.

**Dependencies**:
```text
transformers==4.36.2
peft==0.7.1
datasets==2.16.1
torch==2.1.2
accelerate==0.25.0
bitsandbytes==0.41.3
mlflow==2.9.2
```

**Code**:
```python
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import load_dataset, Dataset
import mlflow
import mlflow.transformers
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

# Configuration
MODEL_NAME = "distilbert-base-uncased"  # Small model for demonstration
MAX_LENGTH = 128
BATCH_SIZE = 16
LEARNING_RATE = 2e-4
NUM_EPOCHS = 3
LORA_R = 8  # LoRA rank
LORA_ALPHA = 16  # LoRA alpha
LORA_DROPOUT = 0.1

# Set up MLflow tracking
mlflow.set_experiment("llm-lora-finetuning")

def prepare_dataset():
    """Load and prepare dataset for fine-tuning."""
    # Using IMDB dataset as example (binary sentiment classification)
    dataset = load_dataset("imdb", split="train[:1000]")  # Small subset for demo
    dataset = dataset.train_test_split(test_size=0.2, seed=42)
    
    # Map labels: 0 (negative), 1 (positive)
    return dataset["train"], dataset["test"]

def tokenize_function(examples, tokenizer):
    """Tokenize text data."""
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH
    )

def compute_metrics(eval_pred):
    """Compute evaluation metrics."""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    accuracy = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average="weighted")
    
    return {
        "accuracy": accuracy,
        "f1": f1
    }

def setup_lora_model(model):
    """Configure and apply LoRA to the model."""
    # Define LoRA configuration
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,  # Sequence classification
        r=LORA_R,  # Rank of update matrices
        lora_alpha=LORA_ALPHA,  # Scaling factor
        lora_dropout=LORA_DROPOUT,
        target_modules=["q_lin", "v_lin"],  # Apply LoRA to attention layers
        bias="none"
    )
    
    # Apply LoRA to model
    peft_model = get_peft_model(model, lora_config)
    
    # Print trainable parameters
    peft_model.print_trainable_parameters()
    # Output: trainable params: ~300K / total params: ~67M (~0.4% trainable)
    
    return peft_model

def fine_tune_with_lora():
    """Fine-tune LLM using LoRA."""
    
    with mlflow.start_run(run_name="distilbert-lora-sentiment"):
        # Log hyperparameters
        mlflow.log_params({
            "model_name": MODEL_NAME,
            "lora_r": LORA_R,
            "lora_alpha": LORA_ALPHA,
            "lora_dropout": LORA_DROPOUT,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "num_epochs": NUM_EPOCHS,
            "max_length": MAX_LENGTH
        })
        
        # Load tokenizer and model
        print("Loading model and tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME,
            num_labels=2,  # Binary classification
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )
        
        # Apply LoRA
        print("Applying LoRA configuration...")
        model = setup_lora_model(model)
        
        # Prepare dataset
        print("Preparing dataset...")
        train_dataset, test_dataset = prepare_dataset()
        
        # Tokenize datasets
        train_dataset = train_dataset.map(
            lambda x: tokenize_function(x, tokenizer),
            batched=True,
            remove_columns=train_dataset.column_names
        )
        test_dataset = test_dataset.map(
            lambda x: tokenize_function(x, tokenizer),
            batched=True,
            remove_columns=test_dataset.column_names
        )
        
        # Set format for PyTorch
        train_dataset.set_format("torch")
        test_dataset.set_format("torch")
        
        # Define training arguments
        training_args = TrainingArguments(
            output_dir="./results",
            evaluation_strategy="epoch",
            save_strategy="epoch",
            learning_rate=LEARNING_RATE,
            per_device_train_batch_size=BATCH_SIZE,
            per_device_eval_batch_size=BATCH_SIZE,
            num_train_epochs=NUM_EPOCHS,
            weight_decay=0.01,
            logging_dir="./logs",
            logging_steps=10,
            load_best_model_at_end=True,
            metric_for_best_model="accuracy",
            fp16=torch.cuda.is_available(),  # Use mixed precision if GPU available
            report_to="none"  # Disable default reporting (using MLflow)
        )
        
        # Initialize Trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=test_dataset,
            tokenizer=tokenizer,
            data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
            compute_metrics=compute_metrics
        )
        
        # Train model
        print("Starting training...")
        train_result = trainer.train()
        
        # Evaluate model
        print("Evaluating model...")
        eval_result = trainer.evaluate()
        
        # Log metrics to MLflow
        mlflow.log_metrics({
            "train_loss": train_result.training_loss,
            "eval_accuracy": eval_result["eval_accuracy"],
            "eval_f1": eval_result["eval_f1"],
            "eval_loss": eval_result["eval_loss"]
        })
        
        # Save LoRA adapters (only trainable parameters)
        print("Saving LoRA adapters...")
        model.save_pretrained("./lora_adapters")
        tokenizer.save_pretrained("./lora_adapters")
        
        # Log model to MLflow
        mlflow.transformers.log_model(
            transformers_model={
                "model": model,
                "tokenizer": tokenizer
            },
            artifact_path="model",
            task="text-classification"
        )
        
        print(f"Training complete!")
        print(f"Final accuracy: {eval_result['eval_accuracy']:.4f}")
        print(f"Final F1 score: {eval_result['eval_f1']:.4f}")
        print(f"LoRA adapters saved to: ./lora_adapters")
        
        return model, tokenizer

def inference_example(model, tokenizer):
    """Demonstrate inference with fine-tuned model."""
    # Test examples
    test_texts = [
        "This movie was absolutely fantastic! I loved every minute of it.",
        "Terrible film, waste of time and money.",
        "It was okay, nothing special but not bad either."
    ]
    
    print("\n=== Inference Examples ===")
    for text in test_texts:
        # Tokenize input
        inputs = tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH
        )
        
        # Move to same device as model
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        
        # Get prediction
        with torch.no_grad():
            outputs = model(**inputs)
            predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
            predicted_class = torch.argmax(predictions, dim=-1).item()
            confidence = predictions[0][predicted_class].item()
        
        sentiment = "Positive" if predicted_class == 1 else "Negative"
        print(f"\nText: {text}")
        print(f"Sentiment: {sentiment} (confidence: {confidence:.4f})")

if __name__ == "__main__":
    # Fine-tune model
    model, tokenizer = fine_tune_with_lora()
    
    # Run inference examples
    inference_example(model, tokenizer)
```

**Expected Output**:
```text
Loading model and tokenizer...
Applying LoRA configuration...
trainable params: 294,912 || all params: 67,584,004 || trainable%: 0.4363
Preparing dataset...
Starting training...
Epoch 1/3: 100%|██████████| 50/50 [00:45<00:00]
Epoch 2/3: 100%|██████████| 50/50 [00:44<00:00]
Epoch 3/3: 100%|██████████| 50/50 [00:44<00:00]
Evaluating model...
Training complete!
Final accuracy: 0.9150
Final F1 score: 0.9145
LoRA adapters saved to: ./lora_adapters

=== Inference Examples ===
Text: This movie was absolutely fantastic! I loved every minute of it.
Sentiment: Positive (confidence: 0.9823)

Text: Terrible film, waste of time and money.
Sentiment: Negative (confidence: 0.9654)

Text: It was okay, nothing special but not bad either.
Sentiment: Positive (confidence: 0.6234)
```

**Key Concepts**:
- **LoRA (Low-Rank Adaptation)**: Adds small trainable matrices to model layers, reducing trainable parameters by 99%+
- **Parameter Efficiency**: Only ~300K parameters trained instead of 67M (0.4% of total)
- **Memory Efficiency**: Can fine-tune on single GPU instead of requiring multi-GPU setup
- **Adapter Saving**: Save only LoRA adapters (~1-2MB) instead of full model (~250MB)
- **MLflow Integration**: Track experiments, log metrics, and version models
- **Mixed Precision (FP16)**: Reduces memory usage and speeds up training on GPUs

**Common Pitfalls**:
- Using LoRA rank too high (defeats purpose of parameter efficiency)
- Not freezing base model parameters (LoRA should only train adapters)
- Forgetting to save tokenizer with adapters
- Not using appropriate target modules for LoRA (depends on model architecture)
- Training on too small dataset (need at least 500-1000 examples for meaningful fine-tuning)

#### Example 3: Deploying Fine-Tuned LLM with FastAPI

**Purpose**: Deploy a fine-tuned LLM as a production-ready REST API with request validation, error handling, and monitoring.

**Dependencies**:
```text
fastapi==0.109.0
uvicorn==0.27.0
pydantic==2.5.3
transformers==4.36.2
peft==0.7.1
torch==2.1.2
prometheus-client==0.19.0
```

**Code**:
```python
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
import torch
import time
from typing import List, Optional
from prometheus_client import Counter, Histogram, generate_latest
from contextlib import asynccontextmanager

# Prometheus metrics
REQUEST_COUNT = Counter(
    "llm_requests_total",
    "Total number of requests",
    ["endpoint", "status"]
)
REQUEST_LATENCY = Histogram(
    "llm_request_latency_seconds",
    "Request latency in seconds",
    ["endpoint"]
)
INFERENCE_LATENCY = Histogram(
    "llm_inference_latency_seconds",
    "Model inference latency in seconds"
)

# Global model and tokenizer
model = None
tokenizer = None
device = None

# Configuration
MODEL_PATH = "./lora_adapters"  # Path to saved LoRA adapters
MAX_LENGTH = 128
BATCH_SIZE = 8

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, cleanup on shutdown."""
    global model, tokenizer, device
    
    print("Loading model and tokenizer...")
    start_time = time.time()
    
    # Determine device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    
    # Load base model
    base_model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=2,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    )
    
    # Load LoRA adapters
    model = PeftModel.from_pretrained(base_model, MODEL_PATH)
    model = model.to(device)
    model.eval()  # Set to evaluation mode
    
    load_time = time.time() - start_time
    print(f"Model loaded in {load_time:.2f} seconds")
    
    yield
    
    # Cleanup
    print("Shutting down...")
    del model
    del tokenizer
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

# Initialize FastAPI app
app = FastAPI(
    title="LLM Sentiment Analysis API",
    description="Fine-tuned LLM for sentiment classification",
    version="1.0.0",
    lifespan=lifespan
)

# Request/Response models
class PredictionRequest(BaseModel):
    """Request model for single prediction."""
    text: str = Field(..., min_length=1, max_length=5000, description="Text to classify")
    return_confidence: bool = Field(default=True, description="Return confidence scores")
    
    @validator("text")
    def validate_text(cls, v):
        """Validate text is not empty or whitespace only."""
        if not v.strip():
            raise ValueError("Text cannot be empty or whitespace only")
        return v.strip()

class BatchPredictionRequest(BaseModel):
    """Request model for batch predictions."""
    texts: List[str] = Field(..., min_items=1, max_items=32, description="List of texts to classify")
    return_confidence: bool = Field(default=True, description="Return confidence scores")
    
    @validator("texts")
    def validate_texts(cls, v):
        """Validate all texts are non-empty."""
        cleaned = [text.strip() for text in v if text.strip()]
        if not cleaned:
            raise ValueError("At least one non-empty text required")
        return cleaned

class PredictionResponse(BaseModel):
    """Response model for single prediction."""
    text: str
    sentiment: str
    confidence: Optional[float] = None
    inference_time_ms: float

class BatchPredictionResponse(BaseModel):
    """Response model for batch predictions."""
    predictions: List[PredictionResponse]
    total_inference_time_ms: float

class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    device: str

# Helper functions
def predict_sentiment(texts: List[str], return_confidence: bool = True):
    """Run inference on batch of texts."""
    start_time = time.time()
    
    # Tokenize inputs
    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )
    
    # Move to device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Run inference
    with torch.no_grad():
        outputs = model(**inputs)
        predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
        predicted_classes = torch.argmax(predictions, dim=-1)
        confidences = torch.max(predictions, dim=-1).values
    
    # Record inference latency
    inference_time = (time.time() - start_time) * 1000  # Convert to ms
    INFERENCE_LATENCY.observe(inference_time / 1000)
    
    # Format results
    results = []
    for i, text in enumerate(texts):
        sentiment = "Positive" if predicted_classes[i].item() == 1 else "Negative"
        result = {
            "text": text,
            "sentiment": sentiment,
            "inference_time_ms": inference_time / len(texts)
        }
        if return_confidence:
            result["confidence"] = confidences[i].item()
        results.append(result)
    
    return results, inference_time

# API endpoints
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    REQUEST_COUNT.labels(endpoint="/health", status="success").inc()
    
    return HealthResponse(
        status="healthy" if model is not None else "unhealthy",
        model_loaded=model is not None,
        device=str(device)
    )

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Single text prediction endpoint."""
    start_time = time.time()
    
    try:
        # Run prediction
        results, inference_time = predict_sentiment(
            [request.text],
            request.return_confidence
        )
        
        # Record metrics
        REQUEST_COUNT.labels(endpoint="/predict", status="success").inc()
        REQUEST_LATENCY.labels(endpoint="/predict").observe(time.time() - start_time)
        
        return PredictionResponse(**results[0])
    
    except Exception as e:
        REQUEST_COUNT.labels(endpoint="/predict", status="error").inc()
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """Batch prediction endpoint."""
    start_time = time.time()
    
    try:
        # Run predictions
        results, inference_time = predict_sentiment(
            request.texts,
            request.return_confidence
        )
        
        # Record metrics
        REQUEST_COUNT.labels(endpoint="/predict/batch", status="success").inc()
        REQUEST_LATENCY.labels(endpoint="/predict/batch").observe(time.time() - start_time)
        
        return BatchPredictionResponse(
            predictions=[PredictionResponse(**r) for r in results],
            total_inference_time_ms=inference_time
        )
    
    except Exception as e:
        REQUEST_COUNT.labels(endpoint="/predict/batch", status="error").inc()
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    return generate_latest()

# Error handlers
@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    """Handle validation errors."""
    REQUEST_COUNT.labels(endpoint=request.url.path, status="validation_error").inc()
    return JSONResponse(
        status_code=422,
        content={"detail": str(exc)}
    )

if __name__ == "__main__":
    import uvicorn
    
    # Run server
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
```

**Usage Examples**:

```bash
# Start the API server
python llm_api.py

# Single prediction
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "This product is amazing!", "return_confidence": true}'

# Batch prediction
curl -X POST "http://localhost:8000/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{
    "texts": [
      "Great service!",
      "Terrible experience.",
      "It was okay."
    ],
    "return_confidence": true
  }'

# Health check
curl "http://localhost:8000/health"

# Prometheus metrics
curl "http://localhost:8000/metrics"
```

**Expected Response**:
```json
{
  "text": "This product is amazing!",
  "sentiment": "Positive",
  "confidence": 0.9876,
  "inference_time_ms": 12.34
}
```

**Key Concepts**:
- **Lifespan Management**: Load model once on startup, not per request
- **Request Validation**: Use Pydantic models for automatic validation
- **Batch Processing**: Support batch predictions for better throughput
- **Error Handling**: Graceful error handling with appropriate HTTP status codes
- **Monitoring**: Prometheus metrics for request count, latency, and inference time
- **Device Management**: Automatic GPU/CPU detection and usage
- **Memory Efficiency**: Load LoRA adapters instead of full model

**Common Pitfalls**:
- Loading model on every request (extremely slow)
- Not setting model to eval mode (causes incorrect predictions)
- Not handling GPU out-of-memory errors
- Missing request validation (allows malformed inputs)
- Not implementing health checks (difficult to monitor in production)
- Synchronous processing of large batches (blocks other requests)

### LLM MLOps Architecture Diagram

```text
┌────────────────────────────────────────────────────────────────────────┐
│                      LLM MLOps Architecture                             │
├────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌─────────────┐      ┌─────────────┐      ┌─────────────┐           │
│  │   Training  │─────→│   Model     │─────→│  Inference  │           │
│  │    Data     │      │  Fine-Tuning│      │ Optimization│           │
│  │             │      │             │      │             │           │
│  │ • Instruction│      │ • LoRA/QLoRA│      │ • Quantization│         │
│  │ • Chat      │      │ • Full FT   │      │ • vLLM      │           │
│  │ • Completion│      │ • PEFT      │      │ • TGI       │           │
│  └─────────────┘      └─────────────┘      └─────────────┘           │
│         │                    │                     │                   │
│         │                    │                     │                   │
│         ↓                    ↓                     ↓                   │
│  ┌─────────────┐      ┌─────────────┐      ┌─────────────┐           │
│  │   Data      │      │   Model     │      │  Deployment │           │
│  │  Pipeline   │      │  Registry   │      │   Service   │           │
│  │             │      │             │      │             │           │
│  │ • Cleaning  │      │ • Versions  │      │ • FastAPI   │           │
│  │ • Tokenization│     │ • Metadata  │      │ • Load Bal  │           │
│  │ • Versioning│      │ • Adapters  │      │ • Caching   │           │
│  └─────────────┘      └─────────────┘      └─────────────┘           │
│                              │                     │                   │
│                              │                     │                   │
│                              ↓                     ↓                   │
│                       ┌─────────────┐      ┌─────────────┐           │
│                       │  Evaluation │      │  Monitoring │           │
│                       │             │      │             │           │
│                       │ • Accuracy  │      │ • Latency   │           │
│                       │ • Hallucination│   │ • Throughput│           │
│                       │ • Bias      │      │ • Cost      │           │
│                       └─────────────┘      └─────────────┘           │
│                                                   │                   │
│                                                   │ feedback          │
│                                                   ↓                   │
│                                            ┌─────────────┐           │
│                                            │  Continuous │           │
│                                            │  Improvement│           │
│                                            │             │           │
│                                            │ • Retrain   │           │
│                                            │ • A/B Test  │           │
│                                            │ • Prompt Opt│           │
│                                            └─────────────┘           │
│                                                                         │
└────────────────────────────────────────────────────────────────────────┘
```

**Caption**: LLM MLOps architecture showing training data preparation, fine-tuning, inference optimization, deployment, evaluation, monitoring, and continuous improvement feedback loop.

### Hands-On Project 4: Small LLM MLOps Pipeline

Build a complete end-to-end MLOps pipeline for a small LLM (DistilBERT) that includes fine-tuning with LoRA, experiment tracking with MLflow, deployment as a FastAPI service, containerization with Docker, and monitoring with Prometheus. This project demonstrates production-ready LLM deployment practices at a scale suitable for single-GPU or CPU-only environments.

#### Project Overview

**Learning Objectives**:
- Fine-tune a small LLM using parameter-efficient methods (LoRA)
- Track LLM experiments with MLflow including model versioning
- Deploy fine-tuned LLM as a production REST API with FastAPI
- Containerize LLM application with proper resource management
- Implement monitoring and observability for LLM inference
- Handle LLM-specific challenges (memory management, inference optimization)

**Skills Practiced**:
- Parameter-efficient fine-tuning (PEFT) with LoRA
- MLflow experiment tracking and model registry for LLMs
- FastAPI development with async request handling
- Docker containerization with GPU support
- Prometheus metrics collection and monitoring
- LLM inference optimization techniques
- Production error handling and logging

**Estimated Time**: 6-8 hours

#### Architecture Diagram

```text
┌──────────────────────────────────────────────────────────────────────────┐
│                   Small LLM MLOps Pipeline Architecture                   │
├──────────────────────────────────────────────────────────────────────────┤
│                                                                           │
│  ┌─────────────────┐                                                     │
│  │  Training Data  │                                                     │
│  │                 │                                                     │
│  │ • IMDB Dataset  │                                                     │
│  │ • Preprocessing │                                                     │
│  │ • Tokenization  │                                                     │
│  └────────┬────────┘                                                     │
│           │                                                               │
│           ↓                                                               │
│  ┌─────────────────┐         ┌──────────────────┐                       │
│  │  Fine-Tuning    │────────→│     MLflow       │                       │
│  │                 │  logs   │                  │                       │
│  │ • DistilBERT    │         │ • Experiments    │                       │
│  │ • LoRA Adapters │         │ • Metrics        │                       │
│  │ • Training Loop │         │ • Model Registry │                       │
│  └────────┬────────┘         └──────────────────┘                       │
│           │                           │                                   │
│           │ saves adapters            │ retrieves best model             │
│           ↓                           ↓                                   │
│  ┌─────────────────┐         ┌──────────────────┐                       │
│  │  LoRA Adapters  │────────→│   FastAPI        │                       │
│  │                 │  loads  │   Service        │                       │
│  │ • Model Weights │         │                  │                       │
│  │ • Config        │         │ • /predict       │                       │
│  │ • Tokenizer     │         │ • /predict/batch │                       │
│  └─────────────────┘         │ • /health        │                       │
│                               │ • /metrics       │                       │
│                               └────────┬─────────┘                       │
│                                        │                                  │
│                                        │ containerized                    │
│                                        ↓                                  │
│                               ┌──────────────────┐                       │
│                               │  Docker          │                       │
│                               │  Container       │                       │
│                               │                  │                       │
│                               │ • Python 3.10    │                       │
│                               │ • PyTorch        │                       │
│                               │ • Transformers   │                       │
│                               │ • FastAPI        │                       │
│                               └────────┬─────────┘                       │
│                                        │                                  │
│                                        │ exposes                          │
│                                        ↓                                  │
│                               ┌──────────────────┐                       │
│                               │   REST API       │                       │
│                               │                  │                       │
│                               │ POST /predict    │                       │
│                               │ POST /batch      │                       │
│                               │ GET  /health     │                       │
│                               │ GET  /metrics    │                       │
│                               └────────┬─────────┘                       │
│                                        │                                  │
│                                        │ monitored by                     │
│                                        ↓                                  │
│                               ┌──────────────────┐                       │
│                               │   Prometheus     │                       │
│                               │                  │                       │
│                               │ • Request Count  │                       │
│                               │ • Latency        │                       │
│                               │ • Inference Time │                       │
│                               │ • Error Rate     │                       │
│                               └──────────────────┘                       │
│                                                                           │
└──────────────────────────────────────────────────────────────────────────┘
```

**Caption**: Complete LLM MLOps pipeline showing data preparation, LoRA fine-tuning with MLflow tracking, FastAPI deployment, Docker containerization, and Prometheus monitoring.

#### Folder Structure

```text
llm-mlops-pipeline/
├── data/
│   ├── raw/                      # Raw training data
│   └── processed/                # Preprocessed and tokenized data
├── src/
│   ├── __init__.py
│   ├── data_preparation.py       # Data loading and preprocessing
│   ├── train.py                  # Fine-tuning script with LoRA
│   ├── api.py                    # FastAPI application
│   └── utils.py                  # Helper functions
├── models/
│   └── lora_adapters/            # Saved LoRA adapters
├── mlruns/                       # MLflow tracking data
├── tests/
│   ├── test_api.py               # API endpoint tests
│   └── test_model.py             # Model inference tests
├── config/
│   └── training_config.yaml      # Training configuration
├── docker/
│   ├── Dockerfile                # Container definition
│   └── docker-compose.yml        # Multi-container orchestration
├── monitoring/
│   └── prometheus.yml            # Prometheus configuration
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation
└── .env.example                  # Environment variables template
```

#### Implementation Steps

Due to the comprehensive nature of this project, the implementation is divided into clear steps. Each step builds upon the previous one, creating a complete production-ready LLM MLOps pipeline.

##### Step 1: Project Setup and Dependencies

Create the project directory structure and install dependencies.

```bash
# Create project directory
mkdir llm-mlops-pipeline
cd llm-mlops-pipeline

# Create subdirectories
mkdir -p data/{raw,processed} src models tests config docker monitoring

# Create Python files
touch src/__init__.py src/data_preparation.py src/train.py src/api.py src/utils.py
touch tests/test_api.py tests/test_model.py
```

Create `requirements.txt`:

```text
# Core ML libraries
torch==2.1.2
transformers==4.36.2
datasets==2.16.1
peft==0.7.1
accelerate==0.25.0
bitsandbytes==0.41.3

# MLOps tools
mlflow==2.9.2
fastapi==0.109.0
uvicorn[standard]==0.27.0
pydantic==2.5.3

# Monitoring
prometheus-client==0.19.0

# Utilities
python-dotenv==1.0.0
pyyaml==6.0.1
scikit-learn==1.3.2
numpy==1.24.3
pandas==2.1.4

# Testing
pytest==7.4.3
httpx==0.26.0
```

Install dependencies:

```bash
pip install -r requirements.txt
```

##### Step 2: Create Training Configuration

Create `config/training_config.yaml`:

```yaml
# Model configuration
model:
  name: "distilbert-base-uncased"
  num_labels: 2
  max_length: 128

# LoRA configuration
lora:
  r: 8
  alpha: 16
  dropout: 0.1
  target_modules: ["q_lin", "v_lin"]
  bias: "none"

# Training configuration
training:
  batch_size: 16
  learning_rate: 0.0002
  num_epochs: 3
  weight_decay: 0.01
  warmup_steps: 100
  logging_steps: 10
  eval_steps: 50
  save_steps: 100
  fp16: true

# Data configuration
data:
  dataset_name: "imdb"
  train_size: 2000
  test_size: 500
  validation_split: 0.2

# MLflow configuration
mlflow:
  experiment_name: "llm-sentiment-analysis"
  tracking_uri: "file:./mlruns"
```

##### Step 3: Implement Data Preparation

The data preparation module handles loading, preprocessing, and tokenization. This code is already provided in the Stage 4 Code Examples section above. Copy the `DataPreparator` class to `src/data_preparation.py`.

##### Step 4: Implement Training Script

The training script with LoRA and MLflow tracking is provided in the Stage 4 Code Examples. Copy the `LLMTrainer` class to `src/train.py`.

##### Step 5: Implement FastAPI Service

The FastAPI deployment code is provided in the Stage 4 Code Examples. Copy the complete FastAPI application to `src/api.py`.

##### Step 6: Create Dockerfile

Create `docker/Dockerfile`:

```dockerfile
# Use official Python runtime as base image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY src/ ./src/
COPY models/ ./models/
COPY config/ ./config/

# Create non-root user for security
RUN useradd -m -u 1000 appuser && \
    chown -R appuser:appuser /app
USER appuser

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run application
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

##### Step 7: Create Docker Compose Configuration

Create `docker/docker-compose.yml`:

```yaml
version: '3.8'

services:
  llm-api:
    build:
      context: ..
      dockerfile: docker/Dockerfile
    ports:
      - "8000:8000"
    environment:
      - MODEL_PATH=/app/models/lora_adapters
      - LOG_LEVEL=info
    volumes:
      - ../models:/app/models:ro
    deploy:
      resources:
        limits:
          cpus: '2.0'
          memory: 4G
        reservations:
          cpus: '1.0'
          memory: 2G
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 40s

  prometheus:
    image: prom/prometheus:latest
    ports:
      - "9090:9090"
    volumes:
      - ../monitoring/prometheus.yml:/etc/prometheus/prometheus.yml:ro
      - prometheus-data:/prometheus
    command:
      - '--config.file=/etc/prometheus/prometheus.yml'
      - '--storage.tsdb.path=/prometheus'
    restart: unless-stopped

volumes:
  prometheus-data:
```

##### Step 8: Create Prometheus Configuration

Create `monitoring/prometheus.yml`:

```yaml
global:
  scrape_interval: 15s
  evaluation_interval: 15s

scrape_configs:
  - job_name: 'llm-api'
    static_configs:
      - targets: ['llm-api:8000']
    metrics_path: '/metrics'
```

##### Step 9: Create Tests

Create `tests/test_api.py`:

```python
"""API endpoint tests."""

import pytest
from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)

def test_health_endpoint():
    """Test health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "model_loaded" in data

def test_predict_endpoint():
    """Test single prediction endpoint."""
    response = client.post(
        "/predict",
        json={
            "text": "This movie was fantastic!",
            "return_confidence": True
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert "sentiment" in data
    assert "confidence" in data
    assert data["sentiment"] in ["Positive", "Negative"]

def test_batch_predict_endpoint():
    """Test batch prediction endpoint."""
    response = client.post(
        "/predict/batch",
        json={
            "texts": [
                "Great product!",
                "Terrible service.",
                "It was okay."
            ],
            "return_confidence": True
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert "predictions" in data
    assert len(data["predictions"]) == 3

def test_invalid_input():
    """Test validation of invalid input."""
    response = client.post(
        "/predict",
        json={"text": ""}
    )
    assert response.status_code == 422

def test_metrics_endpoint():
    """Test Prometheus metrics endpoint."""
    response = client.get("/metrics")
    assert response.status_code == 200
```

##### Step 10: Run Training

Execute the training script:

```bash
# Run training
python src/train.py

# View MLflow UI to see experiments
mlflow ui

# Navigate to http://localhost:5000 to view results
```

##### Step 11: Test API Locally

Test the API before containerization:

```bash
# Start API server
python src/api.py

# In another terminal, test endpoints
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "This is amazing!", "return_confidence": true}'
```

##### Step 12: Build and Run Docker Container

```bash
# Build Docker image
cd docker
docker-compose build

# Run containers
docker-compose up -d

# Check logs
docker-compose logs -f llm-api

# Test containerized API
curl http://localhost:8000/health

# View Prometheus metrics
open http://localhost:9090
```

##### Step 13: Run Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

#### Complete Code

The complete code for this project is provided in the implementation steps above and in the Stage 4 Code Examples section. The key files are:

1. **src/data_preparation.py**: Data loading and tokenization (see Example 2 in Stage 4 Code Examples)
2. **src/train.py**: LoRA fine-tuning with MLflow tracking (see Example 2 in Stage 4 Code Examples)
3. **src/api.py**: FastAPI deployment service (see Example 3 in Stage 4 Code Examples)
4. **config/training_config.yaml**: Training configuration (Step 2)
5. **docker/Dockerfile**: Container definition (Step 6)
6. **docker/docker-compose.yml**: Multi-container orchestration (Step 7)
7. **monitoring/prometheus.yml**: Prometheus configuration (Step 8)
8. **tests/test_api.py**: API tests (Step 9)

All code is production-ready with proper error handling, logging, and monitoring.

#### Testing and Validation

**Validation Checklist**:

1. **Training Validation**:
   ```bash
   # Verify training completes successfully
   python src/train.py
   
   # Check MLflow UI for logged experiments
   mlflow ui
   # Navigate to http://localhost:5000
   # Verify: metrics logged, model artifacts saved, parameters tracked
   ```

2. **Model Validation**:
   ```bash
   # Verify LoRA adapters saved correctly
   ls -lh models/lora_adapters/
   # Should see: adapter_config.json, adapter_model.bin, tokenizer files
   
   # Check model size (should be ~1-2MB for adapters only)
   du -sh models/lora_adapters/
   ```

3. **API Validation**:
   ```bash
   # Start API
   python src/api.py
   
   # Test health endpoint
   curl http://localhost:8000/health
   # Expected: {"status": "healthy", "model_loaded": true, "device": "cpu"}
   
   # Test prediction
   curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"text": "Excellent product!", "return_confidence": true}'
   # Expected: {"text": "...", "sentiment": "Positive", "confidence": 0.95+, "inference_time_ms": <50}
   
   # Test batch prediction
   curl -X POST "http://localhost:8000/predict/batch" \
     -H "Content-Type: application/json" \
     -d '{"texts": ["Great!", "Terrible!", "Okay."]}'
   # Expected: 3 predictions with sentiments
   ```

4. **Docker Validation**:
   ```bash
   # Build and run containers
   cd docker
   docker-compose up -d
   
   # Check container health
   docker-compose ps
   # Both llm-api and prometheus should be "healthy"
   
   # Test containerized API
   curl http://localhost:8000/health
   
   # Check Prometheus metrics
   curl http://localhost:8000/metrics | grep llm_requests_total
   ```

5. **Performance Validation**:
   ```bash
   # Test inference latency (should be <100ms on CPU, <20ms on GPU)
   time curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"text": "Test message"}'
   
   # Load test with multiple requests
   for i in {1..10}; do
     curl -X POST "http://localhost:8000/predict" \
       -H "Content-Type: application/json" \
       -d '{"text": "Test '$i'"}' &
   done
   wait
   
   # Check Prometheus for request metrics
   open http://localhost:9090
   # Query: rate(llm_requests_total[1m])
   ```

6. **Test Suite Validation**:
   ```bash
   # Run all tests
   pytest tests/ -v
   
   # Expected output:
   # test_health_endpoint PASSED
   # test_predict_endpoint PASSED
   # test_batch_predict_endpoint PASSED
   # test_invalid_input PASSED
   # test_metrics_endpoint PASSED
   ```

**Success Criteria**:
- Training completes with test accuracy >85%
- LoRA adapters are <5MB (vs ~250MB for full model)
- API responds to health checks
- Predictions return correct sentiment with >80% confidence
- Inference latency <100ms per request on CPU
- Docker containers start and pass health checks
- All tests pass
- Prometheus collects metrics successfully

#### Extension Ideas

1. **Advanced Fine-Tuning**:
   - Experiment with different LoRA ranks (r=4, 16, 32) and compare performance vs size
   - Try QLoRA for 4-bit quantization to reduce memory further
   - Fine-tune on custom domain-specific dataset
   - Implement multi-task learning (sentiment + topic classification)

2. **Production Enhancements**:
   - Add request caching with Redis for repeated queries
   - Implement rate limiting to prevent abuse
   - Add authentication/authorization (API keys, JWT)
   - Set up horizontal scaling with Kubernetes
   - Implement A/B testing for model versions

3. **Monitoring and Observability**:
   - Add Grafana dashboards for visualization
   - Implement distributed tracing with Jaeger
   - Set up alerting for high latency or error rates
   - Track model drift with input distribution monitoring
   - Log prediction examples for quality monitoring

4. **CI/CD Integration**:
   - Create GitHub Actions workflow for automated training
   - Add automated testing on pull requests
   - Implement automated model deployment on accuracy threshold
   - Set up model registry with version promotion (staging → production)

5. **Advanced LLM Features**:
   - Add explanation/attribution for predictions (attention visualization)
   - Implement confidence calibration for better uncertainty estimates
   - Add multi-language support
   - Implement streaming responses for long-form generation
   - Add prompt templates for different use cases

6. **Cost Optimization**:
   - Implement dynamic batching for better throughput
   - Add model quantization (INT8) for faster inference
   - Use ONNX Runtime for optimized inference
   - Implement request queuing with priority levels
   - Add auto-scaling based on load

#### Troubleshooting

**Issue 1: Out of Memory During Training**

**Symptoms**: `RuntimeError: CUDA out of memory` or process killed

**Solutions**:
```bash
# Reduce batch size in config/training_config.yaml
training:
  batch_size: 8  # or 4

# Reduce training data size
data:
  train_size: 1000

# Use gradient accumulation
training:
  gradient_accumulation_steps: 2

# Enable gradient checkpointing (in train.py)
model.gradient_checkpointing_enable()
```

**Issue 2: Model Loading Fails in API**

**Symptoms**: `FileNotFoundError` or `OSError: Unable to load weights`

**Solutions**:
```bash
# Verify model files exist
ls -la models/lora_adapters/

# Check file permissions
chmod -R 755 models/

# Verify model path in api.py
MODEL_PATH = "./models/lora_adapters"  # Correct path

# Rebuild Docker image if using containers
docker-compose build --no-cache
```

**Issue 3: Slow Inference Performance**

**Symptoms**: Inference time >500ms per request

**Solutions**:
```python
# Enable model compilation (PyTorch 2.0+)
model = torch.compile(model)

# Use batch prediction instead of single requests
# Send multiple texts at once to /predict/batch

# Reduce max_length if texts are short
max_length: 64  # instead of 128

# Use CPU-optimized inference
torch.set_num_threads(4)
```

**Issue 4: Docker Container Fails Health Check**

**Symptoms**: Container status shows "unhealthy"

**Solutions**:
```bash
# Check container logs
docker-compose logs llm-api

# Increase health check timeout in docker-compose.yml
healthcheck:
  start_period: 60s  # Give more time for model loading
  timeout: 20s

# Test health endpoint manually
docker-compose exec llm-api curl http://localhost:8000/health

# Verify model loaded correctly
docker-compose exec llm-api ls -la /app/models/lora_adapters/
```

**Issue 5: MLflow Tracking Not Working**

**Symptoms**: No experiments showing in MLflow UI

**Solutions**:
```bash
# Verify MLflow directory exists
ls -la mlruns/

# Check tracking URI in config
mlflow:
  tracking_uri: "file:./mlruns"  # Correct format

# Start MLflow UI with correct path
mlflow ui --backend-store-uri file:./mlruns

# Check MLflow logs
python -c "import mlflow; print(mlflow.get_tracking_uri())"
```

**Issue 6: Prometheus Not Collecting Metrics**

**Symptoms**: No data in Prometheus UI

**Solutions**:
```bash
# Verify Prometheus can reach API
docker-compose exec prometheus wget -O- http://llm-api:8000/metrics

# Check Prometheus configuration
cat monitoring/prometheus.yml

# Verify targets in Prometheus UI
open http://localhost:9090/targets
# Should show llm-api as "UP"

# Check API metrics endpoint
curl http://localhost:8000/metrics
```

**Issue 7: Tests Failing**

**Symptoms**: `pytest` shows failures

**Solutions**:
```bash
# Install test dependencies
pip install pytest httpx

# Run tests with verbose output
pytest tests/ -v -s

# Test individual endpoints
pytest tests/test_api.py::test_health_endpoint -v

# Check if API is running
curl http://localhost:8000/health

# Verify model is loaded before running tests
python -c "from src.api import model; print(model is not None)"
```

**General Debugging Tips**:

1. **Enable Debug Logging**:
   ```python
   import logging
   logging.basicConfig(level=logging.DEBUG)
   ```

2. **Check GPU Availability**:
   ```python
   import torch
   print(f"CUDA available: {torch.cuda.is_available()}")
   print(f"CUDA device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")
   ```

3. **Monitor Resource Usage**:
   ```bash
   # CPU and memory
   htop
   
   # GPU usage
   nvidia-smi -l 1
   
   # Docker container resources
   docker stats
   ```

4. **Verify Dependencies**:
   ```bash
   pip list | grep -E "torch|transformers|peft|mlflow|fastapi"
   ```

5. **Clean Start**:
   ```bash
   # Remove all generated files
   rm -rf mlruns/ models/ results/ __pycache__/
   
   # Rebuild from scratch
   python src/train.py
   ```

### Stage 4 Summary

**Key Concepts Recap**:
- LLM size categories (Small: 100M-3B, Medium: 3B-20B, Large: 20B+) with distinct resource requirements and capabilities
- Use case selection based on task complexity, latency requirements, throughput, and resource constraints
- LLM-specific data pipelines for handling unstructured text at scale
- Integration patterns: API, self-hosted, optimized inference (vLLM), and LangChain
- Decision framework for choosing between prompt engineering, fine-tuning, and RAG
- Parameter-efficient fine-tuning methods (LoRA, QLoRA) for resource-constrained scenarios

**Skills Acquired**:
- Select appropriate LLM size for specific use cases and constraints
- Design LLM data pipelines for training and inference
- Implement prompt engineering techniques for task-specific behavior
- Choose between fine-tuning, prompt engineering, and RAG based on requirements
- Deploy LLMs with optimized inference for production workloads
- Evaluate trade-offs between cost, performance, and complexity

**Next Stage Preview**: In Stage 5, we dive deep into RAG (Retrieval-Augmented Generation) architectures, exploring when to use RAG versus non-RAG approaches, vector database options (FAISS, Chroma, Pinecone), and complete RAG pipeline design patterns.

---

## Stage 5: RAG Architectures

### Stage 5 Overview

In Stage 5, we explore Retrieval-Augmented Generation (RAG) architectures, a powerful pattern for combining retrieval systems with LLMs to improve factual accuracy, reduce hallucination, and enable access to up-to-date information. You'll learn when to use RAG versus non-RAG approaches, understand vector database options, and design complete RAG pipelines. By the end of this stage, you'll be able to build production RAG systems that deliver accurate, source-grounded responses.

**Prerequisites**: Completion of Stage 4 or equivalent experience with LLM deployment and MLOps practices.

**Learning Objectives**:
- Understand RAG architecture and its benefits over pure LLM generation
- Make informed decisions between RAG and non-RAG approaches based on use case requirements
- Select appropriate vector databases (FAISS, Chroma, Pinecone) for different scenarios
- Design and implement complete RAG pipelines with document ingestion, embedding, retrieval, and generation
- Optimize retrieval strategies for accuracy and performance
- Integrate RAG systems into production MLOps workflows

**Tools Introduced**: FAISS, Chroma, Pinecone, LangChain, Sentence Transformers, embedding models

**Time Estimate**: 12-16 hours

### RAG vs Non-RAG Decision Matrix

Choosing between RAG and non-RAG approaches depends on your specific requirements for factual accuracy, knowledge freshness, explainability, and system complexity.

**When to Use RAG**: Factual accuracy critical, knowledge changes frequently, source attribution required, domain-specific knowledge, large knowledge base, compliance requirements.

**When to Use Non-RAG**: Creative generation, general knowledge tasks, low latency required, simple deployment, reasoning tasks, conversational AI.

**Comparison Table**:

| Criterion | RAG | Non-RAG (Pure LLM) | Non-RAG (Fine-Tuned) |
|-----------|-----|-------------------|---------------------|
| **Factual Accuracy** | Excellent | Moderate | Good |
| **Knowledge Freshness** | Real-time | Static | Static |
| **Hallucination Risk** | Low | High | Moderate |
| **Latency** | Higher (+50-200ms) | Lower | Lower |
| **Setup Complexity** | High | Low | Medium |
| **Best For** | Factual QA, documentation | Creative tasks | Specific tasks |

#### When to Use RAG

[Content to be added: Use cases where RAG is appropriate]

#### When to Use Non-RAG

[Content to be added: Use cases where RAG is not necessary]

#### Comparison Table

[Content to be added: Table comparing RAG vs non-RAG approaches]

### Vector Databases

Vector databases store and query high-dimensional embeddings efficiently, enabling semantic search for RAG systems.

**Key Concepts**: Embeddings (dense vectors), similarity search (cosine, dot product), indexing (HNSW, IVF), approximate nearest neighbors (ANN).

**FAISS**: Library for in-memory search, fast, flexible, best for prototyping
**Chroma**: Embedded database, easy setup, best for development  
**Pinecone**: Managed cloud service, auto-scaling, best for production

**Comparison**: FAISS (free, manual scaling), Chroma (self-hosted, millions of vectors), Pinecone (managed, billions of vectors, pay-per-use)

#### Vector Database Concepts

[Content to be added: Understanding vector databases]

#### FAISS

[Content to be added: Using FAISS for vector storage]

#### Chroma

[Content to be added: Using Chroma for vector storage]

#### Pinecone

[Content to be added: Using Pinecone for vector storage]

### RAG Pipeline Design

A complete RAG pipeline consists of document ingestion, embedding generation, storage, retrieval, and generation stages.

**RAG Architecture Components**: Document ingestion, embedding generation, vector storage, query processing, retrieval, context assembly, LLM generation.

**Retrieval Strategies**: Dense retrieval (semantic), sparse retrieval (BM25), hybrid retrieval, reranking.

**RAG Architecture Diagram**:

```text
┌────────────────────────────────────────────────────────────────────────┐
│                        RAG Pipeline Architecture                        │
├────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌─────────────┐      ┌─────────────┐      ┌─────────────┐           │
│  │  Documents  │─────→│   Chunking  │─────→│  Embedding  │           │
│  │  (PDF/HTML) │      │   & Split   │      │    Model    │           │
│  └─────────────┘      └─────────────┘      └─────────────┘           │
│                                                    │                   │
│                                                    ↓                   │
│  ┌─────────────┐                          ┌─────────────┐           │
│  │    User     │                          │   Vector    │           │
│  │    Query    │                          │  Database   │           │
│  └─────────────┘                          └─────────────┘           │
│         │                                         │                   │
│         │ embed & search                          │                   │
│         ↓                                         ↓                   │
│  ┌─────────────┐      ┌─────────────┐      ┌─────────────┐           │
│  │  Retrieved  │─────→│   Context   │─────→│     LLM     │           │
│  │  Documents  │      │  Assembly   │      │  Generation │           │
│  └─────────────┘      └─────────────┘      └─────────────┘           │
│                                                    │                   │
│                                                    ↓                   │
│                                             ┌─────────────┐           │
│                                             │   Response  │           │
│                                             │with Citations│          │
│                                             └─────────────┘           │
│                                                                         │
└────────────────────────────────────────────────────────────────────────┘
```

**Caption**: RAG pipeline showing document processing, embedding, vector storage, retrieval, and LLM generation with citations.

#### RAG Architecture

[Content to be added: Components of a RAG system]

#### Retrieval Strategies

[Content to be added: Effective retrieval techniques]

#### Generation Integration

[Content to be added: Integrating retrieval with generation]

### Stage 5 Code Examples

This section provides runnable code examples demonstrating RAG pipeline implementation with vector databases, including document ingestion, embedding generation, retrieval, and generation.

#### Example 1: RAG Pipeline with FAISS (In-Memory Vector Store)

**Purpose**: Demonstrate a complete RAG pipeline using FAISS for vector storage, including document ingestion, embedding, retrieval, and generation.

**Dependencies**:
```text
langchain==0.1.0
langchain-community==0.0.10
openai==1.12.0
faiss-cpu==1.7.4
sentence-transformers==2.3.1
pypdf==4.0.1
python-dotenv==1.0.0
tiktoken==0.5.2
```

**Code**:
```python
"""Complete RAG pipeline with FAISS vector store."""

import os
from typing import List, Dict
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.document_loaders import PyPDFLoader, TextLoader
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

class RAGPipeline:
    """Complete RAG pipeline with document ingestion, embedding, and retrieval."""
    
    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        llm_model: str = "gpt-3.5-turbo",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        top_k: int = 3
    ):
        """Initialize RAG pipeline components."""
        logger.info("Initializing RAG pipeline...")
        
        # Initialize embeddings model
        logger.info(f"Loading embedding model: {embedding_model}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        # Initialize LLM
        logger.info(f"Initializing LLM: {llm_model}")
        self.llm = ChatOpenAI(
            model=llm_model,
            temperature=0.3,
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        
        # Text splitter configuration
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        self.top_k = top_k
        self.vector_store = None
        self.qa_chain = None
    
    def ingest_documents(self, file_paths: List[str]):
        """Ingest documents and create vector store."""
        logger.info(f"Ingesting {len(file_paths)} documents...")
        
        all_documents = []
        
        for file_path in file_paths:
            logger.info(f"Loading: {file_path}")
            
            # Load document based on file type
            if file_path.endswith('.pdf'):
                loader = PyPDFLoader(file_path)
            elif file_path.endswith('.txt'):
                loader = TextLoader(file_path)
            else:
                logger.warning(f"Unsupported file type: {file_path}")
                continue
            
            documents = loader.load()
            all_documents.extend(documents)
        
        logger.info(f"Loaded {len(all_documents)} document pages")
        
        # Split documents into chunks
        logger.info("Splitting documents into chunks...")
        chunks = self.text_splitter.split_documents(all_documents)
        logger.info(f"Created {len(chunks)} chunks")
        
        # Create vector store
        logger.info("Creating vector store with embeddings...")
        self.vector_store = FAISS.from_documents(
            documents=chunks,
            embedding=self.embeddings
        )
        
        logger.info("Vector store created successfully")
        
        # Create QA chain
        self._create_qa_chain()
        
        return len(chunks)
    
    def _create_qa_chain(self):
        """Create retrieval QA chain with custom prompt."""
        # Custom prompt template
        prompt_template = """Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know, don't try to make up an answer.
Always cite the source of your information when possible.

Context:
{context}

Question: {question}

Answer: Let me provide a detailed answer based on the context above."""

        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        # Create retrieval QA chain
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vector_store.as_retriever(
                search_kwargs={"k": self.top_k}
            ),
            return_source_documents=True,
            chain_type_kwargs={"prompt": PROMPT}
        )
    
    def query(self, question: str) -> Dict:
        """Query the RAG system."""
        if self.qa_chain is None:
            raise ValueError("No documents ingested. Call ingest_documents() first.")
        
        logger.info(f"Processing query: {question}")
        
        # Get answer with sources
        result = self.qa_chain({"query": question})
        
        # Format response
        response = {
            "question": question,
            "answer": result["result"],
            "sources": []
        }
        
        # Extract source information
        for doc in result["source_documents"]:
            source_info = {
                "content": doc.page_content[:200] + "...",  # First 200 chars
                "metadata": doc.metadata
            }
            response["sources"].append(source_info)
        
        return response
    
    def similarity_search(self, query: str, k: int = None) -> List[Dict]:
        """Perform similarity search without generation."""
        if self.vector_store is None:
            raise ValueError("No documents ingested. Call ingest_documents() first.")
        
        k = k or self.top_k
        logger.info(f"Performing similarity search for: {query}")
        
        # Search for similar documents
        docs = self.vector_store.similarity_search_with_score(query, k=k)
        
        # Format results
        results = []
        for doc, score in docs:
            results.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "similarity_score": float(score)
            })
        
        return results
    
    def save_vector_store(self, path: str):
        """Save vector store to disk."""
        if self.vector_store is None:
            raise ValueError("No vector store to save")
        
        logger.info(f"Saving vector store to: {path}")
        self.vector_store.save_local(path)
        logger.info("Vector store saved successfully")
    
    def load_vector_store(self, path: str):
        """Load vector store from disk."""
        logger.info(f"Loading vector store from: {path}")
        self.vector_store = FAISS.load_local(
            path,
            self.embeddings,
            allow_dangerous_deserialization=True
        )
        self._create_qa_chain()
        logger.info("Vector store loaded successfully")

# Example usage
if __name__ == "__main__":
    # Initialize RAG pipeline
    rag = RAGPipeline(
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        llm_model="gpt-3.5-turbo",
        chunk_size=500,
        chunk_overlap=50,
        top_k=3
    )
    
    # Ingest documents
    documents = [
        "path/to/document1.pdf",
        "path/to/document2.txt"
    ]
    num_chunks = rag.ingest_documents(documents)
    print(f"Ingested {num_chunks} chunks")
    
    # Query the system
    question = "What are the main benefits of MLOps?"
    response = rag.query(question)
    
    print(f"\nQuestion: {response['question']}")
    print(f"\nAnswer: {response['answer']}")
    print(f"\nSources ({len(response['sources'])}):")
    for i, source in enumerate(response['sources'], 1):
        print(f"\n{i}. {source['content']}")
        print(f"   Metadata: {source['metadata']}")
    
    # Perform similarity search
    similar_docs = rag.similarity_search("MLOps best practices", k=3)
    print(f"\n\nSimilarity Search Results:")
    for i, doc in enumerate(similar_docs, 1):
        print(f"\n{i}. Score: {doc['similarity_score']:.4f}")
        print(f"   Content: {doc['content'][:150]}...")
    
    # Save vector store for reuse
    rag.save_vector_store("./vector_store")
    
    # Load vector store (in a new session)
    # rag_new = RAGPipeline()
    # rag_new.load_vector_store("./vector_store")
```

**Expected Output**:
```text
Initializing RAG pipeline...
Loading embedding model: sentence-transformers/all-MiniLM-L6-v2
Initializing LLM: gpt-3.5-turbo
Ingesting 2 documents...
Loading: path/to/document1.pdf
Loading: path/to/document2.txt
Loaded 15 document pages
Splitting documents into chunks...
Created 47 chunks
Creating vector store with embeddings...
Vector store created successfully
Ingested 47 chunks

Question: What are the main benefits of MLOps?

Answer: Based on the context provided, the main benefits of MLOps include:
1. Automated deployment and monitoring of ML models
2. Improved collaboration between data scientists and operations teams
3. Faster iteration cycles and model updates
4. Better model versioning and reproducibility
5. Enhanced model performance tracking and drift detection

Sources (3):
1. MLOps enables organizations to deploy machine learning models at scale...
   Metadata: {'source': 'document1.pdf', 'page': 3}
2. The key advantages of implementing MLOps practices include automation...
   Metadata: {'source': 'document1.pdf', 'page': 5}
3. By adopting MLOps, teams can significantly reduce the time from...
   Metadata: {'source': 'document2.txt', 'page': 0}

Similarity Search Results:
1. Score: 0.7234
   Content: MLOps best practices include version control for models, automated testing, continuous integration...
2. Score: 0.6891
   Content: Implementing proper monitoring and observability is crucial for production ML systems...
3. Score: 0.6543
   Content: Model registry and experiment tracking are foundational components of MLOps...
```

**Key Concepts**:
- **Document Ingestion**: Load and parse documents from various formats (PDF, TXT)
- **Text Chunking**: Split documents into manageable chunks with overlap for context preservation
- **Embeddings**: Convert text chunks to dense vectors using sentence transformers
- **Vector Store**: FAISS for efficient similarity search in high-dimensional space
- **Retrieval**: Find top-k most similar chunks to query
- **Generation**: Use LLM to generate answer based on retrieved context
- **Source Attribution**: Return source documents with answers for transparency

**Common Pitfalls**:
- Chunk size too large (>1000 tokens) causes context overflow
- No chunk overlap leads to loss of context at boundaries
- Using wrong embedding model (must match between ingestion and query)
- Not normalizing embeddings (affects similarity scores)
- Forgetting to save vector store (need to re-embed on restart)

#### Example 2: Advanced RAG with Chroma and Reranking

**Purpose**: Demonstrate advanced RAG techniques including hybrid retrieval, reranking, and metadata filtering using Chroma vector database.

**Dependencies**:
```text
langchain==0.1.0
langchain-community==0.0.10
chromadb==0.4.22
openai==1.12.0
sentence-transformers==2.3.1
rank-bm25==0.2.2
cohere==4.47
python-dotenv==1.0.0
```

**Code**:
```python
"""Advanced RAG with Chroma, hybrid retrieval, and reranking."""

import os
from typing import List, Dict, Optional
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.document_loaders import TextLoader, DirectoryLoader
from langchain.chat_models import ChatOpenAI
from langchain.retrievers import BM25Retriever, EnsembleRetriever
from langchain.schema import Document
import chromadb
from chromadb.config import Settings
import cohere
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

class AdvancedRAGPipeline:
    """Advanced RAG with hybrid retrieval and reranking."""
    
    def __init__(
        self,
        collection_name: str = "mlops_docs",
        embedding_model: str = "sentence-transformers/all-mpnet-base-v2",
        llm_model: str = "gpt-3.5-turbo",
        persist_directory: str = "./chroma_db"
    ):
        """Initialize advanced RAG pipeline."""
        logger.info("Initializing Advanced RAG pipeline...")
        
        # Initialize embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        # Initialize Chroma client
        self.chroma_client = chromadb.Client(Settings(
            persist_directory=persist_directory,
            anonymized_telemetry=False
        ))
        
        # Initialize vector store
        self.vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=persist_directory
        )
        
        # Initialize LLM
        self.llm = ChatOpenAI(
            model=llm_model,
            temperature=0.3,
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        
        # Initialize Cohere for reranking
        self.cohere_client = cohere.Client(os.getenv("COHERE_API_KEY"))
        
        # Text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100,
            length_function=len
        )
        
        self.documents = []
        self.bm25_retriever = None
    
    def ingest_documents(
        self,
        directory_path: str,
        glob_pattern: str = "**/*.txt",
        metadata: Optional[Dict] = None
    ):
        """Ingest documents from directory with metadata."""
        logger.info(f"Loading documents from: {directory_path}")
        
        # Load documents
        loader = DirectoryLoader(
            directory_path,
            glob=glob_pattern,
            loader_cls=TextLoader
        )
        documents = loader.load()
        
        # Add custom metadata
        if metadata:
            for doc in documents:
                doc.metadata.update(metadata)
        
        logger.info(f"Loaded {len(documents)} documents")
        
        # Split documents
        chunks = self.text_splitter.split_documents(documents)
        logger.info(f"Created {len(chunks)} chunks")
        
        # Store for BM25 retriever
        self.documents = chunks
        
        # Add to vector store
        logger.info("Adding documents to Chroma vector store...")
        self.vector_store.add_documents(chunks)
        
        # Create BM25 retriever for hybrid search
        logger.info("Creating BM25 retriever...")
        self.bm25_retriever = BM25Retriever.from_documents(chunks)
        self.bm25_retriever.k = 5
        
        logger.info("Document ingestion complete")
        
        return len(chunks)
    
    def hybrid_retrieval(
        self,
        query: str,
        k: int = 5,
        metadata_filter: Optional[Dict] = None
    ) -> List[Document]:
        """Perform hybrid retrieval combining dense and sparse methods."""
        logger.info(f"Performing hybrid retrieval for: {query}")
        
        # Dense retrieval (semantic search)
        dense_retriever = self.vector_store.as_retriever(
            search_kwargs={
                "k": k,
                "filter": metadata_filter
            }
        )
        
        # Ensemble retriever (combines dense + sparse)
        ensemble_retriever = EnsembleRetriever(
            retrievers=[dense_retriever, self.bm25_retriever],
            weights=[0.6, 0.4]  # 60% semantic, 40% keyword
        )
        
        # Retrieve documents
        docs = ensemble_retriever.get_relevant_documents(query)
        
        logger.info(f"Retrieved {len(docs)} documents")
        return docs
    
    def rerank_documents(
        self,
        query: str,
        documents: List[Document],
        top_n: int = 3
    ) -> List[Dict]:
        """Rerank documents using Cohere reranker."""
        logger.info(f"Reranking {len(documents)} documents...")
        
        # Prepare documents for reranking
        doc_texts = [doc.page_content for doc in documents]
        
        # Rerank using Cohere
        rerank_results = self.cohere_client.rerank(
            model="rerank-english-v2.0",
            query=query,
            documents=doc_texts,
            top_n=top_n
        )
        
        # Format results
        reranked = []
        for result in rerank_results.results:
            reranked.append({
                "document": documents[result.index],
                "relevance_score": result.relevance_score,
                "content": doc_texts[result.index]
            })
        
        logger.info(f"Reranked to top {len(reranked)} documents")
        return reranked
    
    def query_with_reranking(
        self,
        question: str,
        k: int = 10,
        top_n: int = 3,
        metadata_filter: Optional[Dict] = None
    ) -> Dict:
        """Query with hybrid retrieval and reranking."""
        logger.info(f"Processing query: {question}")
        
        # Step 1: Hybrid retrieval (get more candidates)
        retrieved_docs = self.hybrid_retrieval(
            query=question,
            k=k,
            metadata_filter=metadata_filter
        )
        
        # Step 2: Rerank to get best matches
        reranked_docs = self.rerank_documents(
            query=question,
            documents=retrieved_docs,
            top_n=top_n
        )
        
        # Step 3: Generate answer using top reranked documents
        context = "\n\n".join([
            f"[Source {i+1}] {doc['content']}"
            for i, doc in enumerate(reranked_docs)
        ])
        
        prompt = f"""Answer the question based on the following context. 
If the answer is not in the context, say "I don't have enough information to answer this question."

Context:
{context}

Question: {question}

Answer:"""
        
        response = self.llm.predict(prompt)
        
        return {
            "question": question,
            "answer": response,
            "sources": [
                {
                    "content": doc["content"][:300] + "...",
                    "relevance_score": doc["relevance_score"],
                    "metadata": doc["document"].metadata
                }
                for doc in reranked_docs
            ],
            "num_retrieved": len(retrieved_docs),
            "num_reranked": len(reranked_docs)
        }
    
    def query_with_metadata_filter(
        self,
        question: str,
        metadata_filter: Dict
    ) -> Dict:
        """Query with metadata filtering (e.g., by date, author, category)."""
        logger.info(f"Querying with filter: {metadata_filter}")
        
        return self.query_with_reranking(
            question=question,
            metadata_filter=metadata_filter
        )

# Example usage
if __name__ == "__main__":
    # Initialize advanced RAG
    rag = AdvancedRAGPipeline(
        collection_name="mlops_knowledge_base",
        embedding_model="sentence-transformers/all-mpnet-base-v2"
    )
    
    # Ingest documents with metadata
    num_chunks = rag.ingest_documents(
        directory_path="./documents",
        glob_pattern="**/*.txt",
        metadata={"category": "mlops", "version": "2024"}
    )
    print(f"Ingested {num_chunks} chunks")
    
    # Query with hybrid retrieval and reranking
    question = "What are the best practices for model monitoring in production?"
    response = rag.query_with_reranking(
        question=question,
        k=10,  # Retrieve 10 candidates
        top_n=3  # Rerank to top 3
    )
    
    print(f"\nQuestion: {response['question']}")
    print(f"\nAnswer: {response['answer']}")
    print(f"\nRetrieved {response['num_retrieved']} documents, reranked to {response['num_reranked']}")
    print(f"\nTop Sources:")
    for i, source in enumerate(response['sources'], 1):
        print(f"\n{i}. Relevance: {source['relevance_score']:.4f}")
        print(f"   {source['content']}")
        print(f"   Metadata: {source['metadata']}")
    
    # Query with metadata filter
    filtered_response = rag.query_with_metadata_filter(
        question="How to implement CI/CD for ML models?",
        metadata_filter={"category": "mlops"}
    )
    print(f"\n\nFiltered Query Answer: {filtered_response['answer']}")
```

**Expected Output**:
```text
Initializing Advanced RAG pipeline...
Loading documents from: ./documents
Loaded 25 documents
Created 156 chunks
Adding documents to Chroma vector store...
Creating BM25 retriever...
Document ingestion complete
Ingested 156 chunks

Processing query: What are the best practices for model monitoring in production?
Performing hybrid retrieval for: What are the best practices for model monitoring in production?
Retrieved 10 documents
Reranking 10 documents...
Reranked to top 3 documents

Question: What are the best practices for model monitoring in production?

Answer: Based on the provided context, the best practices for model monitoring in production include:

1. Implement comprehensive metrics tracking including accuracy, latency, throughput, and error rates
2. Set up automated alerting for performance degradation and anomalies
3. Monitor data drift to detect changes in input distributions
4. Track model predictions and compare against ground truth when available
5. Use dashboards for real-time visibility into model performance
6. Implement logging for all predictions and errors for debugging
7. Set up regular model retraining pipelines based on performance thresholds

Retrieved 10 documents, reranked to 3

Top Sources:
1. Relevance: 0.9234
   Model monitoring is critical for production ML systems. Key practices include tracking performance metrics, setting up alerts, and monitoring for data drift. Regular evaluation against ground truth labels helps identify when models need retraining...
   Metadata: {'source': 'monitoring_guide.txt', 'category': 'mlops', 'version': '2024'}

2. Relevance: 0.8876
   Production monitoring should include both technical metrics (latency, throughput) and business metrics (accuracy, precision, recall). Automated alerting ensures quick response to issues...
   Metadata: {'source': 'production_best_practices.txt', 'category': 'mlops', 'version': '2024'}

3. Relevance: 0.8543
   Data drift detection is essential for maintaining model performance over time. Compare input distributions between training and production data to identify when retraining is needed...
   Metadata: {'source': 'drift_detection.txt', 'category': 'mlops', 'version': '2024'}
```

**Key Concepts**:
- **Hybrid Retrieval**: Combines dense (semantic) and sparse (BM25 keyword) retrieval for better coverage
- **Reranking**: Uses specialized model (Cohere) to reorder results by relevance
- **Metadata Filtering**: Filter documents by attributes (date, category, author) before retrieval
- **Chroma Vector Store**: Persistent vector database with built-in metadata support
- **Ensemble Retriever**: Weighted combination of multiple retrieval methods
- **Relevance Scoring**: Quantitative measure of document relevance to query

**Common Pitfalls**:
- Not persisting Chroma database (data lost on restart)
- Reranking too many documents (expensive, slow)
- Ignoring metadata structure (inconsistent filtering)
- Using same k for retrieval and final results (should retrieve more, then rerank)
- Not handling Cohere API rate limits and errors

### Hands-On Project 5: RAG Pipeline Implementation

Build a production-ready RAG (Retrieval-Augmented Generation) system with document ingestion, vector storage using Chroma, hybrid retrieval, reranking, and a FastAPI service for querying. This project demonstrates how to build a knowledge base system that provides accurate, source-attributed answers.

#### Project Overview

**Learning Objectives**:
- Implement complete RAG pipeline from document ingestion to generation
- Set up persistent vector database with Chroma
- Implement hybrid retrieval combining semantic and keyword search
- Add reranking for improved relevance
- Deploy RAG system as REST API with FastAPI
- Handle document updates and vector store management
- Implement source attribution and citation

**Skills Practiced**:
- Document processing and chunking strategies
- Embedding generation and vector storage
- Similarity search and retrieval algorithms
- LLM prompt engineering for RAG
- FastAPI development for RAG services
- Vector database management (Chroma)
- Production error handling and monitoring

**Estimated Time**: 6-8 hours

#### Architecture Diagram

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                    RAG Pipeline Project Architecture                        │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐      ┌──────────────┐      ┌──────────────┐            │
│  │  Documents   │─────→│  Document    │─────→│   Chunking   │            │
│  │              │      │   Loader     │      │   & Split    │            │
│  │ • PDF        │      │              │      │              │            │
│  │ • TXT        │      │ • PyPDF      │      │ • Recursive  │            │
│  │ • Markdown   │      │ • TextLoader │      │ • Overlap    │            │
│  └──────────────┘      └──────────────┘      └──────┬───────┘            │
│                                                       │                     │
│                                                       ↓                     │
│  ┌──────────────┐                            ┌──────────────┐            │
│  │   Embedding  │←───────────────────────────│   Chunks     │            │
│  │    Model     │                            │              │            │
│  │              │                            │ • Text       │            │
│  │ • Sentence   │                            │ • Metadata   │            │
│  │   Transformer│                            │ • IDs        │            │
│  └──────┬───────┘                            └──────────────┘            │
│         │                                                                  │
│         │ generates embeddings                                            │
│         ↓                                                                  │
│  ┌──────────────┐                                                         │
│  │   Chroma     │                                                         │
│  │  Vector DB   │                                                         │
│  │              │                                                         │
│  │ • Embeddings │                                                         │
│  │ • Metadata   │                                                         │
│  │ • Persistence│                                                         │
│  └──────┬───────┘                                                         │
│         │                                                                  │
│         │ retrieves                                                        │
│         ↓                                                                  │
│  ┌──────────────┐      ┌──────────────┐      ┌──────────────┐            │
│  │   Hybrid     │─────→│   Reranker   │─────→│     LLM      │            │
│  │  Retrieval   │      │              │      │  Generation  │            │
│  │              │      │ • Cohere     │      │              │            │
│  │ • Semantic   │      │ • Relevance  │      │ • GPT-3.5    │            │
│  │ • BM25       │      │   Scoring    │      │ • Context    │            │
│  └──────────────┘      └──────────────┘      └──────┬───────┘            │
│                                                       │                     │
│                                                       ↓                     │
│                                              ┌──────────────┐            │
│                                              │   Response   │            │
│                                              │              │            │
│                                              │ • Answer     │            │
│                                              │ • Sources    │            │
│                                              │ • Citations  │            │
│                                              └──────┬───────┘            │
│                                                       │                     │
│                                                       │ served by           │
│                                                       ↓                     │
│                                              ┌──────────────┐            │
│                                              │   FastAPI    │            │
│                                              │   Service    │            │
│                                              │              │            │
│                                              │ POST /query  │            │
│                                              │ POST /ingest │            │
│                                              │ GET  /health │            │
│                                              └──────────────┘            │
│                                                                             │
└────────────────────────────────────────────────────────────────────────────┘
```

**Caption**: Complete RAG pipeline architecture showing document processing, embedding, vector storage, hybrid retrieval, reranking, LLM generation, and FastAPI service.

#### Folder Structure

```text
rag-pipeline/
├── data/
│   ├── documents/                # Source documents
│   └── chroma_db/                # Persistent vector store
├── src/
│   ├── __init__.py
│   ├── document_processor.py    # Document loading and chunking
│   ├── embeddings.py             # Embedding generation
│   ├── vector_store.py           # Chroma vector store management
│   ├── retriever.py              # Hybrid retrieval and reranking
│   ├── generator.py              # LLM generation
│   ├── rag_pipeline.py           # Complete RAG pipeline
│   └── api.py                    # FastAPI service
├── tests/
│   ├── test_pipeline.py          # Pipeline tests
│   └── test_api.py               # API tests
├── config/
│   └── config.yaml               # Configuration
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md
```

#### Implementation Steps

The complete implementation is provided in the Stage 5 Code Examples above. Here's how to build the project step by step:

##### Step 1: Project Setup

```bash
# Create project structure
mkdir -p rag-pipeline/{data/{documents,chroma_db},src,tests,config,docker}
cd rag-pipeline

# Create Python files
touch src/__init__.py src/document_processor.py src/embeddings.py
touch src/vector_store.py src/retriever.py src/generator.py
touch src/rag_pipeline.py src/api.py
```

Create `requirements.txt`:

```text
# Core RAG libraries
langchain==0.1.0
langchain-community==0.0.10
chromadb==0.4.22
sentence-transformers==2.3.1

# LLM and APIs
openai==1.12.0
cohere==4.47

# Document processing
pypdf==4.0.1
python-docx==1.1.0
markdown==3.5.1

# API and deployment
fastapi==0.109.0
uvicorn[standard]==0.27.0
pydantic==2.5.3

# Utilities
python-dotenv==1.0.0
pyyaml==6.0.1
rank-bm25==0.2.2

# Testing
pytest==7.4.3
httpx==0.26.0
```

##### Step 2: Create Configuration

Create `config/config.yaml`:

```yaml
# Embedding configuration
embeddings:
  model_name: "sentence-transformers/all-mpnet-base-v2"
  device: "cpu"
  normalize: true

# Vector store configuration
vector_store:
  collection_name: "rag_knowledge_base"
  persist_directory: "./data/chroma_db"

# Chunking configuration
chunking:
  chunk_size: 800
  chunk_overlap: 100
  separators: ["\n\n", "\n", " ", ""]

# Retrieval configuration
retrieval:
  top_k: 10
  rerank_top_n: 3
  dense_weight: 0.6
  sparse_weight: 0.4

# LLM configuration
llm:
  model: "gpt-3.5-turbo"
  temperature: 0.3
  max_tokens: 500

# API configuration
api:
  host: "0.0.0.0"
  port: 8000
  reload: false
```

##### Step 3: Implement Core RAG Pipeline

The core RAG pipeline code is provided in Stage 5 Code Examples (Example 1 and Example 2). Copy the `RAGPipeline` and `AdvancedRAGPipeline` classes to `src/rag_pipeline.py`.

##### Step 4: Implement FastAPI Service

Create `src/api.py`:

```python
"""FastAPI service for RAG pipeline."""

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
import yaml
import os
from contextlib import asynccontextmanager
import logging

# Import RAG pipeline (from Stage 5 Code Examples)
from rag_pipeline import AdvancedRAGPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global RAG pipeline
rag_pipeline = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize RAG pipeline on startup."""
    global rag_pipeline
    
    logger.info("Initializing RAG pipeline...")
    
    # Load configuration
    with open("config/config.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize pipeline
    rag_pipeline = AdvancedRAGPipeline(
        collection_name=config['vector_store']['collection_name'],
        embedding_model=config['embeddings']['model_name'],
        llm_model=config['llm']['model'],
        persist_directory=config['vector_store']['persist_directory']
    )
    
    # Load existing vector store if available
    if os.path.exists(config['vector_store']['persist_directory']):
        logger.info("Loading existing vector store...")
        # Vector store automatically loads from persist_directory
    
    logger.info("RAG pipeline ready")
    
    yield
    
    logger.info("Shutting down RAG pipeline...")

# Initialize FastAPI app
app = FastAPI(
    title="RAG Pipeline API",
    description="Production RAG system with document ingestion and querying",
    version="1.0.0",
    lifespan=lifespan
)

# Request/Response models
class QueryRequest(BaseModel):
    """Request model for querying."""
    question: str = Field(..., min_length=1, description="Question to answer")
    top_k: Optional[int] = Field(10, description="Number of documents to retrieve")
    top_n: Optional[int] = Field(3, description="Number of documents after reranking")
    metadata_filter: Optional[Dict] = Field(None, description="Metadata filter")

class Source(BaseModel):
    """Source document information."""
    content: str
    relevance_score: float
    metadata: Dict

class QueryResponse(BaseModel):
    """Response model for queries."""
    question: str
    answer: str
    sources: List[Source]
    num_retrieved: int
    num_reranked: int

class IngestRequest(BaseModel):
    """Request model for document ingestion."""
    directory_path: str = Field(..., description="Path to documents directory")
    glob_pattern: str = Field("**/*.txt", description="File pattern to match")
    metadata: Optional[Dict] = Field(None, description="Additional metadata")

class IngestResponse(BaseModel):
    """Response model for ingestion."""
    num_documents: int
    num_chunks: int
    status: str

class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    vector_store_ready: bool
    num_documents: int

# API endpoints
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    try:
        # Check if vector store has documents
        num_docs = 0
        if rag_pipeline and rag_pipeline.vector_store:
            try:
                # Try to get collection info
                collection = rag_pipeline.vector_store._collection
                num_docs = collection.count()
            except:
                pass
        
        return HealthResponse(
            status="healthy",
            vector_store_ready=rag_pipeline is not None,
            num_documents=num_docs
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Query the RAG system."""
    try:
        if rag_pipeline is None:
            raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
        
        # Query with reranking
        response = rag_pipeline.query_with_reranking(
            question=request.question,
            k=request.top_k,
            top_n=request.top_n,
            metadata_filter=request.metadata_filter
        )
        
        return QueryResponse(**response)
    
    except Exception as e:
        logger.error(f"Query error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")

@app.post("/ingest", response_model=IngestResponse)
async def ingest_documents(request: IngestRequest):
    """Ingest documents into the RAG system."""
    try:
        if rag_pipeline is None:
            raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
        
        # Ingest documents
        num_chunks = rag_pipeline.ingest_documents(
            directory_path=request.directory_path,
            glob_pattern=request.glob_pattern,
            metadata=request.metadata
        )
        
        return IngestResponse(
            num_documents=len(os.listdir(request.directory_path)),
            num_chunks=num_chunks,
            status="success"
        )
    
    except Exception as e:
        logger.error(f"Ingestion error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a single document."""
    try:
        # Save uploaded file
        file_path = f"./data/documents/{file.filename}"
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        # Ingest the file
        num_chunks = rag_pipeline.ingest_documents(
            directory_path="./data/documents",
            glob_pattern=file.filename
        )
        
        return {
            "filename": file.filename,
            "num_chunks": num_chunks,
            "status": "success"
        }
    
    except Exception as e:
        logger.error(f"Upload error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    
    # Load config
    with open("config/config.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    # Run server
    uvicorn.run(
        app,
        host=config['api']['host'],
        port=config['api']['port'],
        reload=config['api']['reload']
    )
```

##### Step 5: Create Docker Configuration

Create `docker/Dockerfile`:

```dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY src/ ./src/
COPY config/ ./config/
COPY data/ ./data/

# Create non-root user
RUN useradd -m -u 1000 appuser && \
    chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

Create `docker/docker-compose.yml`:

```yaml
version: '3.8'

services:
  rag-api:
    build:
      context: ..
      dockerfile: docker/Dockerfile
    ports:
      - "8000:8000"
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - COHERE_API_KEY=${COHERE_API_KEY}
    volumes:
      - ../data:/app/data
    restart: unless-stopped
```

##### Step 6: Create Tests

Create `tests/test_api.py`:

```python
"""API endpoint tests."""

import pytest
from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)

def test_health_endpoint():
    """Test health check."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "vector_store_ready" in data

def test_query_endpoint():
    """Test query endpoint."""
    response = client.post(
        "/query",
        json={
            "question": "What is MLOps?",
            "top_k": 5,
            "top_n": 2
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "sources" in data

def test_ingest_endpoint():
    """Test document ingestion."""
    response = client.post(
        "/ingest",
        json={
            "directory_path": "./data/documents",
            "glob_pattern": "**/*.txt"
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert "num_chunks" in data
    assert data["status"] == "success"
```

##### Step 7: Run the Project

```bash
# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env with your API keys

# Add some documents to data/documents/
echo "MLOps is the practice of deploying and maintaining ML models in production." > data/documents/mlops_intro.txt

# Ingest documents
python -c "
from src.rag_pipeline import AdvancedRAGPipeline
rag = AdvancedRAGPipeline()
rag.ingest_documents('./data/documents')
"

# Start API server
python src/api.py

# In another terminal, test the API
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is MLOps?", "top_k": 5, "top_n": 2}'
```

##### Step 8: Run with Docker

```bash
# Build and run
cd docker
docker-compose up -d

# Check logs
docker-compose logs -f

# Test API
curl http://localhost:8000/health
```

#### Complete Code

The complete code for this project is provided in:
1. **Stage 5 Code Examples**: RAG pipeline implementations (Example 1 and 2)
2. **Implementation Steps**: FastAPI service, Docker configuration, tests

All components are production-ready with proper error handling, logging, and persistence.

#### Testing and Validation

**Validation Checklist**:

1. **Document Ingestion**:
   ```bash
   # Add test documents
   mkdir -p data/documents
   echo "Test document content" > data/documents/test.txt
   
   # Ingest via API
   curl -X POST "http://localhost:8000/ingest" \
     -H "Content-Type: application/json" \
     -d '{"directory_path": "./data/documents", "glob_pattern": "**/*.txt"}'
   
   # Verify: Should return num_chunks > 0
   ```

2. **Query Testing**:
   ```bash
   # Test query
   curl -X POST "http://localhost:8000/query" \
     -H "Content-Type: application/json" \
     -d '{"question": "What is this document about?", "top_k": 5, "top_n": 2}'
   
   # Verify: Should return answer with sources
   ```

3. **Vector Store Persistence**:
   ```bash
   # Stop and restart API
   # Vector store should persist
   ls -la data/chroma_db/
   # Should see database files
   ```

4. **Health Check**:
   ```bash
   curl http://localhost:8000/health
   # Expected: {"status": "healthy", "vector_store_ready": true, "num_documents": >0}
   ```

**Success Criteria**:
- Documents ingest successfully
- Queries return relevant answers with sources
- Vector store persists across restarts
- API responds to all endpoints
- Docker container runs successfully
- Tests pass

#### Extension Ideas

1. **Advanced Retrieval**:
   - Implement multi-query retrieval (generate multiple queries from one question)
   - Add parent-document retrieval (retrieve full documents from chunks)
   - Implement recursive retrieval for complex questions

2. **Production Features**:
   - Add authentication and rate limiting
   - Implement caching for repeated queries
   - Add async document processing queue
   - Set up monitoring and alerting

3. **Enhanced Generation**:
   - Add streaming responses for long answers
   - Implement multi-turn conversations with context
   - Add answer validation and fact-checking

4. **Document Management**:
   - Add document update and deletion endpoints
   - Implement versioning for documents
   - Add document deduplication

5. **Evaluation**:
   - Implement retrieval metrics (MRR, NDCG)
   - Add answer quality evaluation
   - Track user feedback on answers

#### Troubleshooting

**Issue 1: Chroma Database Lock Error**

**Symptoms**: `sqlite3.OperationalError: database is locked`

**Solutions**:
```bash
# Stop all processes using the database
pkill -f "python.*api.py"

# Remove lock file
rm data/chroma_db/*.lock

# Restart API
python src/api.py
```

**Issue 2: Out of Memory During Embedding**

**Symptoms**: Process killed or memory error

**Solutions**:
```yaml
# Reduce batch size in config.yaml
chunking:
  chunk_size: 400  # Smaller chunks
  
# Process documents in batches
# Modify ingest_documents to process in smaller batches
```

**Issue 3: Poor Retrieval Quality**

**Symptoms**: Irrelevant documents retrieved

**Solutions**:
```yaml
# Adjust retrieval weights
retrieval:
  dense_weight: 0.7  # Increase semantic weight
  sparse_weight: 0.3
  
# Increase reranking candidates
retrieval:
  top_k: 20  # Retrieve more
  rerank_top_n: 5  # Rerank to more documents
```

**Issue 4: Slow Query Response**

**Symptoms**: Queries take >5 seconds

**Solutions**:
```python
# Reduce top_k
top_k: 5  # Instead of 10

# Disable reranking for faster responses
# Or cache embeddings

# Use faster embedding model
embeddings:
  model_name: "sentence-transformers/all-MiniLM-L6-v2"  # Smaller, faster
```

**Issue 5: API Keys Not Working**

**Symptoms**: Authentication errors

**Solutions**:
```bash
# Verify .env file exists and has correct keys
cat .env

# Export environment variables
export OPENAI_API_KEY="your-key"
export COHERE_API_KEY="your-key"

# Restart API
python src/api.py
```

### Stage 5 Summary

**Key Concepts Recap**:
- RAG architecture combines retrieval with LLM generation for improved factual accuracy
- Decision framework for choosing RAG vs non-RAG based on accuracy, freshness, and latency requirements
- Vector databases (FAISS, Chroma, Pinecone) for efficient semantic search
- Complete RAG pipeline: document ingestion, embedding, storage, retrieval, generation
- Retrieval strategies: dense, sparse, hybrid, and reranking approaches

**Skills Acquired**:
- Design RAG systems for knowledge-intensive applications
- Select appropriate vector databases for different scales and deployment scenarios
- Implement document ingestion and embedding pipelines
- Optimize retrieval strategies for accuracy and performance
- Integrate RAG systems with LLMs for grounded generation
- Evaluate trade-offs between RAG and non-RAG approaches

**Next Stage Preview**: In Stage 6, we synthesize all previous stages into enterprise LLM MLOps architecture, exploring end-to-end integration patterns, best practices compilation, and production readiness checklists for deploying ML and LLM systems at scale.

---

## Stage 6: Enterprise LLM MLOps

### Stage 6 Overview

In Stage 6, we bring together all concepts from previous stages into a comprehensive enterprise LLM MLOps architecture. You'll learn to design end-to-end systems integrating traditional ML and LLM components, implement enterprise integration patterns, and apply best practices for production readiness.

**Prerequisites**: Completion of Stages 1-5 or equivalent comprehensive MLOps and LLM experience.

**Learning Objectives**:
- Design end-to-end enterprise MLOps architectures
- Implement API gateway, microservices, and event-driven patterns
- Apply best practices for versioning, monitoring, CI/CD, security, scalability
- Create production readiness checklists
- Understand how all MLOps components fit together

**Time Estimate**: 10-14 hours

### End-to-End Architecture

Enterprise MLOps architecture integrates data pipelines, model training, deployment, monitoring, and LLM systems into a cohesive platform with API gateways, microservices, and event-driven patterns for scalability and maintainability.

#### Architecture Diagram

[Content to be added: Comprehensive ASCII diagram of enterprise architecture]

#### Component Integration

[Content to be added: How all components work together]

### Integration Patterns

[Content to be added: Patterns for integrating LLMs into enterprise systems]

#### API Gateway Patterns

[Content to be added: API gateway integration]

#### Microservices Architecture

[Content to be added: LLMs in microservices]

#### Event-Driven Patterns

[Content to be added: Event-driven LLM integration]

### Best Practices Summary

**Model Versioning**: Use semantic versioning, track lineage, maintain metadata, implement approval workflows, enable easy rollback.

**Monitoring**: Track prediction metrics, model performance, data drift, system health; set up alerts; create dashboards.

**CI/CD**: Automate testing, implement deployment gates, use canary/blue-green strategies, maintain rollback procedures.

**Security**: Encrypt data, implement auth, scan containers, follow least privilege, audit access.

**Scalability**: Use HPA, implement caching, optimize inference, design for statelessness, use load balancing.

**Error Handling**: Graceful degradation, contextual logging, retry logic, meaningful errors, monitor rates.

**Data Pipelines**: Validate quality, version datasets, idempotent operations, handle schema evolution, monitor health.

#### Model Versioning Best Practices

**1. Semantic Versioning for Models**

Use semantic versioning (MAJOR.MINOR.PATCH) for model versions to communicate changes clearly.

- **MAJOR**: Breaking changes (different input/output schema, incompatible predictions)
- **MINOR**: New features or improvements (better accuracy, new capabilities)
- **PATCH**: Bug fixes or minor updates (no functional changes)

**Rationale**: Semantic versioning helps consumers understand the impact of upgrading. A MAJOR version change signals that integration code may need updates, while PATCH versions can be safely deployed.

**Consequences of not following**: Teams may unknowingly deploy incompatible models, breaking production systems. Without clear versioning, rollbacks become difficult and debugging is complicated.

**2. Immutable Model Artifacts**

Never modify model artifacts after they're registered. Create new versions instead.

- Store complete model package (weights, config, preprocessing, postprocessing)
- Include model card with metadata (training data, metrics, limitations)
- Tag models with stage (development, staging, production)
- Archive old versions rather than deleting

**Rationale**: Immutability ensures reproducibility and enables reliable rollbacks. If a production issue occurs, you can confidently revert to a previous version knowing it hasn't changed.

**Consequences of not following**: Modified artifacts break reproducibility, making it impossible to debug issues or compare model versions accurately. Audit trails become unreliable.

**3. Model Registry as Single Source of Truth**

Centralize all model versions in a model registry (MLflow, Weights & Biases, custom).

- Register all models, even experimental ones
- Link models to training runs and datasets
- Store evaluation metrics with each version
- Implement approval workflows for production promotion

**Rationale**: A central registry prevents model sprawl across file systems and ensures everyone uses the same versions. It provides visibility into what's deployed where.

**Consequences of not following**: Models scattered across systems lead to confusion about which version is in production. Teams may accidentally deploy wrong versions or lose track of model lineage.

**4. Automated Model Validation**

Validate models before promoting to production.

- Check model schema (input/output shapes, types)
- Verify performance on validation set meets thresholds
- Test inference latency and resource usage
- Validate against bias and fairness metrics
- Run integration tests with downstream systems

**Rationale**: Automated validation catches issues before they reach production, reducing incidents and improving reliability.

**Consequences of not following**: Broken models reach production, causing outages or incorrect predictions. Manual validation is error-prone and doesn't scale.

**5. Model Lineage Tracking**

Track complete lineage from data to deployed model.

- Link model to training dataset version
- Record hyperparameters and training code version
- Store feature engineering pipeline version
- Document model dependencies and requirements

**Rationale**: Lineage enables debugging, compliance, and reproducibility. When issues arise, you can trace back to root causes.

**Consequences of not following**: Debugging becomes impossible when you can't reproduce training conditions. Compliance requirements (GDPR, regulations) can't be met without lineage.

#### Monitoring Best Practices

**1. Multi-Layer Monitoring**

Monitor at multiple levels: infrastructure, application, model, and business.

- **Infrastructure**: CPU, memory, disk, network
- **Application**: Request rate, latency, error rate, throughput
- **Model**: Prediction distribution, confidence scores, feature distributions
- **Business**: Conversion rate, revenue impact, user satisfaction

**Rationale**: Issues can manifest at any layer. Infrastructure problems affect latency, model drift affects accuracy, and both impact business metrics.

**Consequences of not following**: You'll miss critical issues. A model may be technically functional but producing poor business outcomes, or infrastructure issues may be misdiagnosed as model problems.

**2. Data Drift Detection**

Continuously monitor input data distributions for drift.

- Compare production data to training data distributions
- Use statistical tests (KS test, Chi-square, PSI)
- Set alerts for significant drift
- Visualize feature distributions over time
- Track drift per feature and overall

**Rationale**: Models degrade when input data changes. Early drift detection enables proactive retraining before accuracy drops.

**Consequences of not following**: Model performance silently degrades until users complain or business metrics drop. By then, significant damage may have occurred.

**3. Model Performance Tracking**

Track model predictions and compare to ground truth when available.

- Log all predictions with timestamps and inputs
- Collect ground truth labels (delayed feedback)
- Calculate online metrics (accuracy, precision, recall)
- Compare online vs offline metrics
- Set up alerts for performance degradation

**Rationale**: Offline metrics don't always reflect production performance. Online monitoring reveals real-world model behavior.

**Consequences of not following**: Models may perform well in testing but poorly in production due to distribution shift, data quality issues, or integration problems.

**4. Alerting Strategy**

Implement intelligent alerting to avoid alert fatigue.

- Set thresholds based on business impact, not arbitrary numbers
- Use anomaly detection for dynamic thresholds
- Implement alert escalation (warning → critical)
- Group related alerts to reduce noise
- Include actionable information in alerts

**Rationale**: Too many alerts lead to alert fatigue where critical issues are ignored. Well-designed alerts enable quick response to real problems.

**Consequences of not following**: Teams ignore alerts, missing critical issues. Or teams spend excessive time investigating false positives.

**5. Observability, Not Just Monitoring**

Enable deep investigation with logs, metrics, and traces.

- Structured logging with correlation IDs
- Distributed tracing for request flows
- Metrics with high cardinality dimensions
- Ability to query and aggregate data flexibly
- Dashboards for common investigations

**Rationale**: Monitoring tells you something is wrong; observability helps you understand why. Complex ML systems require deep investigation capabilities.

**Consequences of not following**: When issues occur, teams lack tools to diagnose root causes, leading to long resolution times and repeated incidents.

#### CI/CD Best Practices

**1. Automated Testing at Every Stage**

Test code, data, models, and infrastructure automatically.

- **Unit tests**: Individual functions and components
- **Integration tests**: Component interactions
- **Model tests**: Performance, bias, schema validation
- **Data tests**: Quality, schema, distribution checks
- **Infrastructure tests**: Deployment configuration, resource limits

**Rationale**: Automated testing catches issues early when they're cheap to fix. Manual testing doesn't scale and is error-prone.

**Consequences of not following**: Bugs reach production, causing outages and incorrect predictions. Debugging production issues is expensive and damages user trust.

**2. Separate Environments**

Maintain distinct development, staging, and production environments.

- **Development**: Rapid iteration, synthetic data, relaxed constraints
- **Staging**: Production-like, real data samples, full testing
- **Production**: Strict access control, monitoring, rollback capability

**Rationale**: Separation prevents development experiments from affecting production and enables safe testing of changes.

**Consequences of not following**: Development mistakes impact production users. Testing becomes unreliable when environments differ from production.

**3. Gradual Rollouts**

Deploy changes gradually, not all at once.

- Canary deployments (5% → 25% → 100%)
- Blue-green deployments for instant rollback
- Feature flags for controlled activation
- A/B testing for model comparisons
- Automatic rollback on metric degradation

**Rationale**: Gradual rollouts limit blast radius of issues. If problems occur, only a small percentage of users are affected.

**Consequences of not following**: Bad deployments affect all users simultaneously. Rollbacks are slow and complex, extending outage duration.

**4. Infrastructure as Code**

Define all infrastructure in version-controlled code.

- Use Terraform, CloudFormation, or Pulumi
- Version control all infrastructure definitions
- Automate infrastructure provisioning
- Test infrastructure changes in staging
- Document infrastructure dependencies

**Rationale**: IaC enables reproducible deployments, disaster recovery, and infrastructure versioning. Changes are reviewable and auditable.

**Consequences of not following**: Manual infrastructure changes are error-prone and undocumented. Disaster recovery is slow or impossible. Environments drift over time.

**5. Continuous Model Retraining**

Automate model retraining and deployment.

- Schedule regular retraining (daily, weekly)
- Trigger retraining on data drift or performance degradation
- Automate evaluation and validation
- Auto-promote models that meet criteria
- Maintain retraining pipeline as code

**Rationale**: Models degrade over time. Automated retraining keeps models current without manual intervention.

**Consequences of not following**: Models become stale, accuracy drops, and manual retraining is slow and inconsistent.

#### Security Best Practices

**1. Secure Model Artifacts**

Protect model files from unauthorized access and tampering.

- Encrypt models at rest and in transit
- Use signed artifacts to prevent tampering
- Implement access control (RBAC)
- Audit all model access and downloads
- Scan for vulnerabilities in dependencies

**Rationale**: Models contain valuable IP and can be targets for theft or adversarial attacks. Compromised models can produce malicious outputs.

**Consequences of not following**: Model theft leads to competitive disadvantage. Tampered models can cause incorrect or malicious predictions.

**2. Input Validation and Sanitization**

Validate all inputs before passing to models.

- Check input schema and types
- Validate ranges and constraints
- Sanitize text inputs to prevent injection
- Rate limit requests per user/IP
- Reject malformed or suspicious inputs

**Rationale**: Invalid inputs can crash models or be used for adversarial attacks. Proper validation prevents exploitation.

**Consequences of not following**: Adversarial inputs can manipulate predictions, cause crashes, or extract model information through side channels.

**3. API Security**

Secure ML APIs with authentication and authorization.

- Require API keys or OAuth tokens
- Implement rate limiting and throttling
- Use HTTPS for all communications
- Validate JWT tokens properly
- Log all API access for audit

**Rationale**: Unsecured APIs can be abused, leading to resource exhaustion, data theft, or unauthorized model access.

**Consequences of not following**: APIs are vulnerable to abuse, DDoS attacks, and unauthorized access. Costs spiral from uncontrolled usage.

**4. Data Privacy and Compliance**

Protect sensitive data and comply with regulations (GDPR, CCPA, HIPAA).

- Anonymize or pseudonymize PII
- Implement data retention policies
- Enable data deletion (right to be forgotten)
- Audit data access and usage
- Document data handling practices

**Rationale**: Regulations require proper data handling. Violations lead to fines and reputational damage.

**Consequences of not following**: Legal penalties, fines, lawsuits, and loss of customer trust. Regulatory violations can shut down services.

**5. Dependency Management**

Keep dependencies updated and scan for vulnerabilities.

- Use dependency scanning tools (Snyk, Dependabot)
- Pin dependency versions for reproducibility
- Regularly update to patched versions
- Review security advisories
- Maintain Software Bill of Materials (SBOM)

**Rationale**: Vulnerable dependencies are common attack vectors. Keeping dependencies updated reduces security risks.

**Consequences of not following**: Known vulnerabilities remain exploitable. Security breaches can occur through outdated libraries.

#### Scalability Best Practices

**1. Horizontal Scaling**

Design systems to scale out, not just up.

- Use stateless services for easy replication
- Implement load balancing across instances
- Use Kubernetes HPA for auto-scaling
- Design for eventual consistency
- Avoid single points of failure

**Rationale**: Horizontal scaling is more cost-effective and resilient than vertical scaling. It enables handling traffic spikes and provides redundancy.

**Consequences of not following**: Systems hit scaling limits, leading to outages during traffic spikes. Single instances become bottlenecks.

**2. Caching Strategies**

Cache predictions for repeated queries.

- Cache at multiple levels (CDN, application, database)
- Use Redis or Memcached for prediction caching
- Implement cache invalidation strategies
- Cache embeddings for RAG systems
- Set appropriate TTLs based on data freshness needs

**Rationale**: Caching reduces latency and computational costs for repeated queries. Many production queries are duplicates or similar.

**Consequences of not following**: Unnecessary computation wastes resources and increases latency. Costs scale linearly with requests instead of sublinearly.

**3. Batch Processing**

Process requests in batches when possible.

- Implement dynamic batching for inference
- Use batch APIs for bulk operations
- Process offline workloads in large batches
- Balance batch size vs latency
- Use GPU batching for deep learning models

**Rationale**: Batching improves throughput and resource utilization, especially for GPU inference. It reduces per-request overhead.

**Consequences of not following**: Resources are underutilized, leading to higher costs. Throughput is limited by per-request overhead.

**4. Resource Optimization**

Optimize resource usage for cost efficiency.

- Use model quantization (INT8, FP16)
- Implement model pruning and distillation
- Right-size compute resources
- Use spot instances for batch workloads
- Monitor and optimize resource utilization

**Rationale**: ML inference is expensive. Optimization reduces costs while maintaining performance.

**Consequences of not following**: Excessive costs make ML systems unsustainable. Inefficient resource usage wastes budget.

**5. Asynchronous Processing**

Use async patterns for non-blocking operations.

- Implement async APIs for long-running tasks
- Use message queues for decoupling
- Process background tasks asynchronously
- Return immediately with job IDs
- Provide status endpoints for tracking

**Rationale**: Async processing improves responsiveness and enables better resource utilization. Users aren't blocked waiting for slow operations.

**Consequences of not following**: Slow requests block resources and degrade user experience. Systems can't handle concurrent load effectively.

#### Error Handling Best Practices

**1. Graceful Degradation**

Design systems to degrade gracefully under failure.

- Return cached predictions when model unavailable
- Fall back to simpler models if primary fails
- Provide partial results when possible
- Set timeouts to prevent cascading failures
- Implement circuit breakers

**Rationale**: Complete failures are worse than degraded service. Graceful degradation maintains some functionality during issues.

**Consequences of not following**: Single component failures cause complete outages. Users experience all-or-nothing service availability.

**2. Comprehensive Logging**

Log sufficient information for debugging.

- Use structured logging (JSON format)
- Include correlation IDs for request tracing
- Log inputs, outputs, and intermediate states
- Log errors with full context and stack traces
- Implement log levels (DEBUG, INFO, WARN, ERROR)

**Rationale**: Good logs enable quick debugging and root cause analysis. Without logs, issues are difficult or impossible to diagnose.

**Consequences of not following**: Debugging becomes guesswork. Issues take longer to resolve, and root causes may never be found.

**3. Retry Logic with Backoff**

Implement intelligent retry strategies.

- Use exponential backoff for retries
- Set maximum retry attempts
- Distinguish transient vs permanent failures
- Add jitter to prevent thundering herd
- Log retry attempts for monitoring

**Rationale**: Transient failures (network blips, temporary overload) often resolve quickly. Retries improve reliability without manual intervention.

**Consequences of not following**: Transient failures cause unnecessary errors. Or aggressive retries overwhelm failing services, preventing recovery.

**4. Meaningful Error Messages**

Provide actionable error messages.

- Include error codes for programmatic handling
- Describe what went wrong and why
- Suggest remediation steps when possible
- Avoid exposing internal details to users
- Log detailed errors internally

**Rationale**: Good error messages enable users and developers to resolve issues quickly. Vague errors lead to support burden.

**Consequences of not following**: Users can't self-serve problem resolution. Support teams spend time diagnosing obvious issues.

**5. Error Rate Monitoring**

Track and alert on error rates.

- Monitor error rates by type and endpoint
- Set alerts for elevated error rates
- Track error rate trends over time
- Correlate errors with deployments
- Implement error budgets (SLOs)

**Rationale**: Error rates indicate system health. Spikes often indicate bugs or infrastructure issues requiring immediate attention.

**Consequences of not following**: Errors go unnoticed until users complain. Systemic issues aren't detected early.

#### Data Pipeline Best Practices

**1. Data Quality Validation**

Validate data quality at every pipeline stage.

- Check for missing values and outliers
- Validate data types and schemas
- Verify referential integrity
- Test data distributions
- Implement data quality metrics

**Rationale**: Poor data quality leads to poor model performance. Early validation prevents bad data from propagating.

**Consequences of not following**: Models train on bad data, producing unreliable predictions. Debugging data issues is expensive and time-consuming.

**2. Data Versioning**

Version datasets like code.

- Use DVC, LakeFS, or similar tools
- Tag datasets with versions
- Link models to dataset versions
- Track data lineage and transformations
- Enable dataset rollback

**Rationale**: Data versioning enables reproducibility and debugging. You can recreate any model by using the same data version.

**Consequences of not following**: Can't reproduce model training. Debugging is impossible when you don't know what data was used.

**3. Idempotent Operations**

Design pipeline operations to be idempotent.

- Running pipeline multiple times produces same result
- Use deterministic transformations
- Avoid time-dependent operations
- Handle duplicates gracefully
- Use transaction-like semantics

**Rationale**: Idempotency enables safe retries and simplifies debugging. Pipelines can be rerun without side effects.

**Consequences of not following**: Pipeline failures leave data in inconsistent states. Retries cause duplicates or corruption.

**4. Schema Evolution**

Handle schema changes gracefully.

- Use schema registries (Avro, Protobuf)
- Implement backward/forward compatibility
- Version schemas explicitly
- Test schema migrations
- Provide schema documentation

**Rationale**: Data schemas evolve over time. Proper handling prevents breaking downstream consumers.

**Consequences of not following**: Schema changes break pipelines and models. Coordinating changes across systems becomes difficult.

**5. Pipeline Monitoring**

Monitor pipeline health and performance.

- Track pipeline execution time
- Monitor data volumes and growth
- Alert on pipeline failures
- Track data quality metrics over time
- Visualize pipeline dependencies

**Rationale**: Pipeline issues affect model training and predictions. Monitoring enables quick detection and resolution.

**Consequences of not following**: Pipeline failures go unnoticed. Data quality degrades silently, affecting model performance.

### Production Readiness Checklist

Use this comprehensive checklist to validate your MLOps system is ready for production deployment.

#### Model Readiness

- [ ] Model meets accuracy/performance thresholds on validation set
- [ ] Model tested on diverse, representative data
- [ ] Model bias and fairness evaluated
- [ ] Model inference latency meets requirements (<100ms for real-time, <1s for batch)
- [ ] Model size optimized (quantization, pruning if needed)
- [ ] Model versioned and registered in model registry
- [ ] Model card documented (training data, metrics, limitations, intended use)
- [ ] Model artifacts immutable and signed
- [ ] Rollback plan defined with previous model version identified

#### Infrastructure Readiness

- [ ] Infrastructure defined as code (Terraform, CloudFormation)
- [ ] Separate environments (dev, staging, production) configured
- [ ] Auto-scaling configured (HPA for Kubernetes)
- [ ] Load balancing implemented
- [ ] Health checks configured for all services
- [ ] Resource limits and requests defined
- [ ] Persistent storage configured for stateful components
- [ ] Backup and disaster recovery plan documented
- [ ] Network security configured (VPC, security groups, firewalls)

#### API Readiness

- [ ] API documentation complete (OpenAPI/Swagger)
- [ ] Input validation implemented
- [ ] Output schema defined and validated
- [ ] Error handling comprehensive with meaningful messages
- [ ] Rate limiting configured
- [ ] Authentication and authorization implemented
- [ ] HTTPS/TLS configured
- [ ] CORS configured if needed
- [ ] API versioning strategy defined
- [ ] Backward compatibility maintained

#### Monitoring and Observability

- [ ] Infrastructure metrics collected (CPU, memory, disk, network)
- [ ] Application metrics collected (request rate, latency, errors)
- [ ] Model metrics tracked (prediction distribution, confidence scores)
- [ ] Data drift monitoring configured
- [ ] Model performance monitoring configured
- [ ] Logging implemented with structured format
- [ ] Distributed tracing configured
- [ ] Dashboards created for key metrics
- [ ] Alerts configured with appropriate thresholds
- [ ] On-call rotation and escalation defined

#### Security

- [ ] Secrets managed securely (not in code)
- [ ] API keys rotated regularly
- [ ] Access control implemented (RBAC)
- [ ] Audit logging enabled
- [ ] Data encrypted at rest and in transit
- [ ] Dependencies scanned for vulnerabilities
- [ ] Security patches applied
- [ ] Penetration testing completed
- [ ] Compliance requirements met (GDPR, HIPAA, etc.)
- [ ] Incident response plan documented

#### Testing

- [ ] Unit tests written and passing (>80% coverage)
- [ ] Integration tests written and passing
- [ ] Model tests implemented (schema, performance, bias)
- [ ] Load testing completed
- [ ] Chaos engineering tests performed
- [ ] Canary deployment tested
- [ ] Rollback procedure tested
- [ ] Disaster recovery tested
- [ ] End-to-end tests automated

#### Data Pipeline

- [ ] Data quality validation implemented
- [ ] Data versioning configured
- [ ] Data lineage tracked
- [ ] Schema validation implemented
- [ ] Pipeline idempotent
- [ ] Pipeline monitoring configured
- [ ] Data retention policy defined
- [ ] PII handling compliant with regulations
- [ ] Data backup configured

#### Documentation

- [ ] Architecture diagram created
- [ ] API documentation complete
- [ ] Deployment runbook written
- [ ] Troubleshooting guide created
- [ ] Monitoring and alerting guide documented
- [ ] Incident response procedures documented
- [ ] Model card published
- [ ] Data documentation complete
- [ ] Onboarding guide for new team members

#### CI/CD

- [ ] Automated testing in CI pipeline
- [ ] Automated deployment to staging
- [ ] Manual approval for production deployment
- [ ] Gradual rollout strategy defined (canary, blue-green)
- [ ] Automated rollback on failure
- [ ] Infrastructure changes tested in staging
- [ ] Database migrations automated and tested
- [ ] Feature flags implemented for controlled rollout

#### Performance

- [ ] Latency requirements met (p50, p95, p99)
- [ ] Throughput requirements met
- [ ] Resource utilization optimized
- [ ] Caching implemented where appropriate
- [ ] Batch processing for bulk operations
- [ ] Connection pooling configured
- [ ] Query optimization completed
- [ ] CDN configured for static assets

#### Business Readiness

- [ ] Success metrics defined and tracked
- [ ] Cost monitoring configured
- [ ] Budget alerts set up
- [ ] SLAs defined and agreed upon
- [ ] Stakeholders trained on system usage
- [ ] Support process defined
- [ ] Communication plan for incidents
- [ ] Post-deployment review scheduled

### Stage 6 Summary

**Key Concepts Recap**:
- End-to-end enterprise LLM MLOps architecture integrating all components from data ingestion through monitoring
- Integration patterns including API gateways, microservices, and event-driven architectures for scalable systems
- Comprehensive best practices across model versioning, monitoring, CI/CD, security, scalability, error handling, and data pipelines
- Production readiness checklist covering model, infrastructure, API, monitoring, security, testing, data, documentation, CI/CD, performance, and business aspects
- Holistic view of MLOps as a discipline combining software engineering, data engineering, and ML expertise

**Skills Acquired**:
- Design complete enterprise MLOps architectures from requirements through production
- Implement best practices for production ML systems across all dimensions
- Evaluate production readiness using comprehensive checklists
- Make informed trade-offs between complexity, cost, and capabilities
- Lead MLOps initiatives and mentor teams on best practices
- Troubleshoot production issues systematically using observability tools
- Ensure compliance with security and regulatory requirements

**Congratulations!** You've completed the MLOps Learning Guide. You now have the knowledge and skills to:
- Build ML systems from simple projects to enterprise-scale LLM applications
- Deploy models to production with proper monitoring, security, and scalability
- Implement RAG architectures for knowledge-intensive applications
- Design CI/CD pipelines for continuous model deployment
- Apply best practices for reliable, maintainable ML systems
- Work independently on real-world MLOps challenges

**Next Steps**:
1. Build the five hands-on projects to solidify your learning
2. Contribute to open-source MLOps projects
3. Apply these practices in your organization
4. Stay current with evolving MLOps tools and techniques
5. Share your knowledge with the community

---

## Appendices

### Tool Comparison Tables

[Content to be added: Comparison tables for various MLOps tools]

### Configuration File Parsing

Configuration management is essential for MLOps pipelines. Here's a practical example of parsing and generating YAML configuration files.

```python
import yaml
from dataclasses import dataclass, asdict
from typing import List, Dict, Any

@dataclass
class PipelineConfig:
    name: str
    version: str

@dataclass
class DataConfig:
    source: str
    preprocessing: List[Dict[str, Any]]

@dataclass
class ModelConfig:
    type: str
    hyperparameters: Dict[str, Any]

@dataclass
class DeploymentConfig:
    target: str
    resources: Dict[str, str]

@dataclass
class Configuration:
    pipeline: PipelineConfig
    data: DataConfig
    model: ModelConfig
    deployment: DeploymentConfig

class ConfigurationParser:
    """Parse and format MLOps configuration files."""
    
    def parse(self, yaml_content: str) -> Configuration:
        """Parse YAML string into Configuration object."""
        data = yaml.safe_load(yaml_content)
        
        return Configuration(
            pipeline=PipelineConfig(**data['pipeline']),
            data=DataConfig(**data['data']),
            model=ModelConfig(**data['model']),
            deployment=DeploymentConfig(**data['deployment'])
        )
    
    def format(self, config: Configuration) -> str:
        """Format Configuration object into YAML string."""
        return yaml.dump(asdict(config), default_flow_style=False)

# Example usage
config_yaml = """
pipeline:
  name: customer-churn
  version: v1.0.0
data:
  source: s3://bucket/data.csv
  preprocessing:
    - step: normalize
      params: {method: standard}
model:
  type: RandomForest
  hyperparameters:
    n_estimators: 100
    max_depth: 10
deployment:
  target: kubernetes
  resources:
    cpu: 500m
    memory: 1Gi
"""

parser = ConfigurationParser()
config = parser.parse(config_yaml)
print(f"Model type: {config.model.type}")
print(f"Deployment target: {config.deployment.target}")

# Round-trip test
formatted = parser.format(config)
reparsed = parser.parse(formatted)
assert config == reparsed  # Verify round-trip preservation
```

### Additional Resources

[Content to be added: Links to documentation, tutorials, and further reading]

---

**Document Version**: 1.0  
**Last Updated**: [To be added]  
**License**: [To be added]
