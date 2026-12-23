[![Awesome](awesome.svg)](https://github.com/AthenaCore/AwesomeResponsibleAI)
[![Maintenance](https://img.shields.io/badge/Maintained%3F-YES-green.svg)](https://github.com/AthenaCore/AwesomeResponsibleAI/graphs/commit-activity)
![GitHub](https://img.shields.io/badge/Release-PROD-yellow.svg)
![GitHub](https://img.shields.io/badge/Languages-MULTI-blue.svg)
![GitHub](https://img.shields.io/badge/License-MIT-lightgrey.svg)
[![GitHub](https://img.shields.io/twitter/follow/athenacoreai.svg?label=Follow)](https://twitter.com/athenacoreai)

# Awesome Responsible AI
A curated list of awesome academic research, books, code of ethics, courses, databases, data sets, frameworks, institutes, maturity models, newsletters, principles, podcasts, regulations, reports, responsible scale policies, tools and standards related to Responsible, Trustworthy, and Human-Centered AI. 

## Main Concepts

### What is AI Governance?
**AI governance** is a system of rules, processes, frameworks, and tools within an organization to ensure the ethical and responsible development of AI.

### What is Human-Centered AI?
**Human-Centered Artificial Intelligence** (HCAI) is an approach to AI development that prioritizes human users' needs, experiences, and well-being.

### What is Open Source AI?
When we refer to a “system,” we are speaking both broadly about a fully functional structure and its discrete structural elements. To be considered Open Source, the requirements are the same, whether applied to a system, a model, weights and parameters, or other structural elements.

An **Open Source AI** is an AI system made available under terms and in a way that grant the freedoms1 to:

- Use the system for any purpose and without having to ask for permission.
- Study how the system works and inspect its components.
- Modify the system for any purpose, including to change its output.
- Share the system for others to use with or without modifications, for any purpose.

[Source](https://opensource.org/ai/open-source-ai-definition)

### What is Responsible AI?
**Responsible AI** (RAI) refers to the development, deployment, and use of artificial intelligence (AI) systems in ways that are ethical, transparent, accountable, and aligned with human values. 

### What is a Responsible AI framework?
Responsible AI frameworks often encompass guidelines, principles, and practices that prioritize fairness, safety, and respect for individual rights.

### What is Trustworthy AI?
**Trustworthy AI** (TAI) refers to artificial intelligence systems designed and deployed to be transparent, robust and respectful of data privacy.

### Why is Responsible, Trustworthy, and Human-Centered AI important?
AI is a transformative and dual-side technology prone to reshape industries, yet it requires careful governance to balance the benefits of automation and insight with protections against unintended social, economic, and security impacts. You can read more about the current wave [here](https://www.thecompendium.ai).

## Content

- [Academic Research](#academic-research)
- [Books](#books)
- [Code of Ethics](#code-of-ethics)
- [Courses](#courses)
- [Data Sets](#data-sets)
- [Databases](#databases)
- [Frameworks](#frameworks)
- [Institutes](#institutes)
- [Maturity Models](#maturity-models)
- [Newsletters](#newsletters)
- [Principles](#principles)
- [Podcasts](#podcasts)
- [Regulations](#regulations)
- [Responsible Scaling Policies](#responsible-scaling-policies)
- [Reports](#reports)
- [Standards](#standards)
- [Tools](#tools)
- [Citing this repository](#Citing-this-repository)

## Academic Research

### Adversarial ML

- Oprea, A. et al. (2023). **Adversarial machine learning: A taxonomy and terminology of attacks and mitigations**. National Institute of Standards and Technology. [Article](https://www.nist.gov/publications/adversarial-machine-learning-taxonomy-and-terminology-attacks-and-mitigations?utm_source=substack&utm_medium=email)

### Artificial General Intelligence (AGI)

- Hendricks, D. et al. (2025). **A definition of AGI**. [Article](https://www.agidefinition.ai)

### Artificial Intelligence Governance (AI Governance)

- Eisenberg, I. W. et al. (2025). **The Unified Control Framework: Establishing a Common Foundation for Enterprise AI Governance, Risk Management and Regulatory Compliance**. arXiv preprint arXiv:2503.05937. [Article](https://arxiv.org/abs/2503.05937) [Visualization](https://ianatcredoai.github.io/UCF_Figures/) `Credo`

### Bias

- Schwartz, R. et al. (2022). **Towards a standard for identifying and managing bias in artificial intelligence** (Vol. 3, p. 00). US Department of Commerce, National Institute of Standards and Technology. [Article](https://www.nist.gov/publications/towards-standard-identifying-and-managing-bias-artificial-intelligence) `NIST`

### Challenges

- D'Amour, A. et al. (2022). **Underspecification presents challenges for credibility in modern machine learning**. Journal of Machine Learning Research, 23(226), 1-61. [Article](https://arxiv.org/abs/2011.03395) `Google`

### Drift

- Ackerman, S. et al. (2021, June). **Machine learning model drift detection via weak data slices**. In 2021 IEEE/ACM Third International Workshop on Deep Learning for Testing and Testing for Deep Learning (DeepTest) (pp. 1-8). IEEE. [Article](https://arxiv.org/pdf/2108.05319.pdf) `IBM`
- Ackerman, S. et al. (2020, February). **FreaAI: Automated extraction of data slices to test machine learning models**. In International Workshop on Engineering Dependable and Secure Machine Learning Systems (pp. 67-83). Cham: Springer International Publishing. [Article](https://arxiv.org/pdf/2108.05620.pdf) `IBM`

### Explainability/Interpretability/Mechanical Interpretability

- Dhurandhar, A. et al. (2018). **Explanations based on the missing: Towards contrastive explanations with pertinent negatives**. Advances in neural information processing systems, 31. [Article](https://papers.nips.cc/paper/7340-explanations-based-on-the-missing-towards-contrastive-explanations-with-pertinent-negatives) `University of Michigan` `IBM Research`
- Dhurandhar, A. et al. (2018). **Improving simple models with confidence profiles**. Advances in Neural Information Processing Systems, 31. [Article](https://papers.nips.cc/paper/8231-improving-simple-models-with-confidence-profiles) `IBM Research`
- Gurumoorthy, K. S. et al. (2019, November). **Efficient data representation by selecting prototypes with importance weights**. In 2019 IEEE International Conference on Data Mining (ICDM) (pp. 260-269). IEEE. [Article](https://arxiv.org/abs/1707.01212) `Amazon Development Center` `IBM Research`
- Hind, M. et al. (2019, January). **TED: Teaching AI to explain its decisions**. In Proceedings of the 2019 AAAI/ACM Conference on AI, Ethics, and Society (pp. 123-129)[Article](https://doi.org/10.1145/3306618.3314273) `IBM Research`
- Lundberg, S. M. et al. (2017). **A unified approach to interpreting model predictions**. Advances in neural information processing systems, 30. [Article](http://papers.nips.cc/paper/7062-a-unified-approach-to-interpreting-model-predictions), [Github](https://github.com/slundberg/shap) `University of Washington`
- Luss, R. et al. (2021, August). **Leveraging latent features for local explanations**. In Proceedings of the 27th ACM SIGKDD conference on knowledge discovery & data mining (pp. 1139-1149). [Article](https://arxiv.org/abs/1905.12698) `IBM Research` `University of Michigan`
- Ribeiro, M. T. et al. (2016, August). **"Why should i trust you?" Explaining the predictions of any classifier**. In Proceedings of the 22nd ACM SIGKDD international conference on knowledge discovery and data mining (pp. 1135-1144). [Article](https://arxiv.org/abs/1602.04938), [Github](https://github.com/marcotcr/lime) `University of Washington`
- Wei, D. et al. (2019, May). **Generalized linear rule models**. In International conference on machine learning (pp. 6687-6696). PMLR. [Article](http://proceedings.mlr.press/v97/wei19a.html) `IBM Research`
- Contrastive Explanations Method with Monotonic Attribute Functions ([Luss et al., 2019](https://arxiv.org/abs/1905.12698))
- Boolean Decision Rules via Column Generation (Light Edition) ([Dash et al., 2018](https://papers.nips.cc/paper/7716-boolean-decision-rules-via-column-generation)) `IBM Research`
- Towards Robust Interpretability with Self-Explaining Neural Networks ([Alvarez-Melis et al., 2018](https://papers.nips.cc/paper/8003-towards-robust-interpretability-with-self-explaining-neural-networks)) `MIT`

An interesting curated collection of articules (updated until 2021) [A Living and Curated Collection of Explainable AI Methods](https://utwente-dmb.github.io/xai-papers/#/).

A shared effort can be found at [Neuronpedia](https://www.neuronpedia.org).

### Ethical Data Products

- Gebru, T. et al. (2021). **Datasheets for datasets**. Communications of the ACM, 64(12), 86-92. [Article](https://arxiv.org/abs/1803.09010) `Google`
- Mitchell, M. et al. (2019, January). **Model cards for model reporting**. In Proceedings of the conference on fairness, accountability, and transparency (pp. 220-229). [Article](https://arxiv.org/abs/1810.03993) `Google`
- Pushkarna, M. et al. (2022, June). **Data cards: Purposeful and transparent dataset documentation for responsible ai**. In Proceedings of the 2022 ACM Conference on Fairness, Accountability, and Transparency (pp. 1776-1826). [Article](https://dl.acm.org/doi/10.1145/3531146.3533231) `Google`
- Rostamzadeh, N. et al. (2022, June). **Healthsheet: development of a transparency artifact for health datasets**. In Proceedings of the 2022 ACM Conference on Fairness, Accountability, and Transparency (pp. 1943-1961). [Article](https://arxiv.org/abs/2202.13028) `Google`
- Saint-Jacques, G. et al. (2020). **Fairness through Experimentation: Inequality in A/B testing as an approach to responsible design**. arXiv preprint arXiv:2002.05819. [Article](https://arxiv.org/pdf/2002.05819) `LinkedIn`

### Evaluation (of model explanations)

- Agarwal, C. et al. (2022). **Openxai: Towards a transparent evaluation of model explanations**. Advances in Neural Information Processing Systems, 35, 15784-15799. [Article](https://arxiv.org/abs/2206.11104)
- Liesenfeld, A. et al. (2024). **Rethinking Open Source Generative AI: Open-Washing and the EU AI Act**. In The 2024 ACM Conference on Fairness, Accountability, and Transparency (FAccT ’24). Rio de Janeiro, Brazil: ACM. [Article](https://pure.mpg.de/rest/items/item_3588217_2/component/file_3588218/content) [Benchmark](https://opening-up-chatgpt.github.io)

### Fairness

- Caton, S. et al. (2024). **Fairness in machine learning: A survey.** ACM Computing Surveys, 56(7), 1-38. [Article](https://dl.acm.org/doi/full/10.1145/3616865)
- Chouldechova, A. (2017). **Fair prediction with disparate impact: A study of bias in recidivism prediction instruments**. Big data, 5(2), 153-163. [Article](https://arxiv.org/abs/1703.00056)
- Chouldechova, A. et al. (2017). **Fairer and more accurate, but for whom?** arXiv preprint arXiv:1707.00046. [Article](https://arxiv.org/abs/1707.00046)
- Coston, A. et al. (2020, January). **Counterfactual risk assessments, evaluation, and fairness**. In Proceedings of the 2020 conference on fairness, accountability, and transparency (pp. 582-593). [Article](https://arxiv.org/abs/1909.00066) 
- Kleinberg, J. et al. (2016). **Inherent trade-offs in the fair determination of risk scores**. arXiv preprint arXiv:1609.05807. [Article](https://arxiv.org/abs/1609.05807)
- Saleiro, P. et al.  (2024). **Aequitas Flow: Streamlining Fair ML Experimentation**. arXiv preprint arXiv:2405.05809. [Article](https://arxiv.org/abs/2405.05809)
- Plečko, D. et al. (2024), **Causal Fairness Analysis**, Foundations and Trends in Machine Learning: Vol. 17, No. 3, pp 1–238. DOI:
10.1561/2200000106. [Article and Materials](https://fairness.causalai.net)
- Saleiro, P. et al. (2018). **Aequitas: A bias and fairness audit toolkit**. arXiv preprint arXiv:1811.05577. [Article](https://arxiv.org/abs/1811.05577)
- Vasudevan, S. et al. (2020, October). **Lift: A scalable framework for measuring fairness in ml applications**. In Proceedings of the 29th ACM international conference on information & knowledge management (pp. 2773-2780). [Article](https://arxiv.org/abs/2008.07433) `LinkedIn`

### Regulation

- Wasil, A. R. et al. (2024). **Verification methods for international AI agreements**. arXiv preprint arXiv:2408.16074. [Article](https://arxiv.org/pdf/2408.16074)

### Representation Engineering

- Zou, A. et al. (2024) **Improving Alignment and Robustness with Circuit Breakers**. [Article](https://www.circuit-breaker.ai)
- Zou, A. et al. (2023) **Representation Engineering: A Top-Down Approach to AI Transparency**. [Article](https://www.ai-transparency.org)
  
### Risk

- Slattery, P., et al. (2024). **The ai risk repository: A comprehensive meta-review, database, and taxonomy of risks from artificial intelligence**. arXiv preprint arXiv:2408.12622. [Article](https://arxiv.org/pdf/2408.12622)

### Systems Risks

- Uuk, R., et al. (2024). **A Taxonomy of Systemic Risks from General-Purpose AI**. arXiv preprint arXiv:2412.07780. [Article](https://arxiv.org/abs/2412.07780)

### Sustainability

- Lacoste, A. et al. (2019). **Quantifying the carbon emissions of machine learning**. arXiv preprint arXiv:1910.09700. [Article](https://arxiv.org/abs/1910.09700)
- Li, P. et al. (2023) **Making AI Less “Thirsty”: Uncovering and Addressing the Secret Water Footprint of AI Models**. arXiv:2304.03271 [Article](https://arxiv.org/pdf/2304.03271)
- Parcollet, T. et al. (2021). **The energy and carbon footprint of training end-to-end speech recognizers**. [Article](https://hal.archives-ouvertes.fr/hal-03190119/document)
- Patterson, D. et al. (2021). **Carbon emissions and large neural network training**. arXiv preprint arXiv:2104.10350. [Article](https://arxiv.org/abs/2104.10350)
- Sculley, D. et al. (2015). **Hidden technical debt in machine learning systems**. Advances in neural information processing systems, 28. [Article](https://proceedings.neurips.cc/paper_files/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf) `Google`
- Sculley, D. et al. (2014, December). **Machine learning: The high interest credit card of technical debt**. In SE4ML: software engineering for machine learning (NIPS 2014 Workshop) (Vol. 111, p. 112). [Article](https://research.google/pubs/pub43146/) `Google`
- Strubell, E. et al. (2019). **Energy and policy considerations for deep learning in NLP**. arXiv preprint arXiv:1906.02243. [Article](https://arxiv.org/abs/1906.02243)
- Sustainable AI: AI for sustainability and the sustainability of AI ([van Wynsberghe, A. 2021](https://link.springer.com/article/10.1007/s43681-021-00043-6)). AI and Ethics, 1-6
- Green Algorithms: Quantifying the carbon emissions of computation ([Lannelongue, L. et al. 2020](https://arxiv.org/abs/2007.07610))
- C.-J. Wu, R. Raghavendra, U. Gupta, B. Acun, N. Ardalani, K. Maeng, G. Chang, F. Aga, J. Huang, C. Bai, M. Gschwind, A. Gupta, M. Ott, A. Melnikov, S. Candido, D. Brooks, G. Chauhan, B. Lee, H.-H. Lee,  K. Hazelwood, **Sustainable AI: Environmental implications, challenges and opportunities**. Proceedings of the 5th Conference on Machine Learning and Systems (MLSys) (2022) vol. 4, pp. 795–813. [Article](https://proceedings.mlsys.org/paper_files/paper/2022/file/462211f67c7d858f663355eff93b745e-Paper.pdf)

### Collections

- Google Research on Responsible AI: [https://research.google/pubs/?collection=responsible-ai](https://research.google/pubs/?collection=responsible-ai) `Google`
- Pipeline-Aware Fairness: [http://fairpipe.dssg.io](http://fairpipe.dssg.io)

### Reproducible/Non-Reproducible Research

**Computational reproducibility** (when the results in a paper can be replicated using the exact code and dataset provided by the authors) is becoming a significant problem not only for academic but for practitionars who want to implement AI in their organizations and aim to resuse ideas from academia. Read more about this problem [here](https://reproducible.cs.princeton.edu). 

- [Papers with Code](https://paperswithcode.com)
- [Papers without Code](https://www.paperswithoutcode.com)

## Books

This section features a curated selection of books.

### Open Access

- Barocas, S., Hardt, M., & Narayanan, A. (2023). **Fairness and machine learning: Limitations and opportunities**. MIT press. [Book](https://www.fairmlbook.org)
- Barrett, M., Gerke, T. & D’Agostino McGowa, L. (2024). **Causal Inference in R** [Book](https://www.r-causal.org) `Causal Inference` `R`
- Biecek, P., & Burzykowski, T. (2021). **Explanatory model analysis: explore, explain, and examine predictive models**. Chapman and Hall/CRC. [Book](https://ema.drwhy.ai) `Explainability` `Interpretability` `Transparency` `R`
- Biecek, P. (2024). **Adversarial Model Analysis**.  [Book](https://ama.drwhy.ai) `Safety` `Red Teaming`
- Cunningham, Scott. (2021) **Causal inference: The mixtape**. Yale university press. [Book](https://mixtape.scunning.com) `Causal Inference`
- Fourrier, C. and et all. (2024) **LLM Evaluation Guidebook**. Github Repository. [Web](https://github.com/huggingface/evaluation-guidebook) `LLM Evaluation`
- Freiesleben, T. & Molnar, C. (2024). **Supervised Machine Learning for Science: How to stop worrying and love your black box.** [Book](https://ml-science-book.com/)
- García Aibar, J. & Pols, A. (2026). **AI Governance Engineering: The Thesis & Body of Knowledge**. [Book](https://aigovernanceengineer.com/bok) `Governance` `Policy-as-Code`
- Huntington-Klein, N. (2012) **The effect: An introduction to research design and causality**. Chapman and Hall/CRC. [Book](https://theeffectbook.net) `Causal Inference`
- Leveson, N. G. (2016). Engineering a safer world: Systems thinking applied to safety. MIT press. [Book](https://direct.mit.edu/books/oa-monograph/2908/Engineering-a-Safer-WorldSystems-Thinking-Applied)
- Kamath, U. et al. (2023) **Applied Causal Inference** [Book](https://appliedcausalinference.github.io/aci_book/)
- Matloff, N et al. (2204) **Data Science Looks at Discrimination** [Book](https://htmlpreview.github.io/?https://github.com/matloff/dsldBook/blob/main/_book/index.html) `Fairness` `R`
- Molnar, C. (2020). **Interpretable Machine Learning**. Lulu.com. [Book](https://christophm.github.io/interpretable-ml-book/) `Explainability` `Interpretability` `Transparency` `R`
- Tegomoh, B. (2025). The Biosecurity Handbook: Biological Security in the AI Era. [Book](biosecurityhandbook.com)
- Tegomoh, B. (2025). The Public Health AI Handbook: Evaluating AI Tools for Public Health Practice. [Book](publichealthaihandbook.com)
- Vizquez, S. & Kubersky, W. (2025) **The Little Book of ML Metrics**. [Book](https://github.com/NannyML/The-Little-Book-of-ML-Metrics) `ML Evaluation`

### Commercial / Propietary / Closed Access

- Trust in Machine Learning ([Varshney, K., 2022](https://www.manning.com/books/trust-in-machine-learning)) `Safety` `Privacy` `Drift` `Fairness` `Interpretability` `Explainability`
- Interpretable AI ([Thampi, A., 2022](https://www.manning.com/books/interpretable-ai)) `Explainability` `Fairness` `Interpretability` 
- AI Fairness ([Mahoney, T., Varshney, K.R., Hind, M., 2020](https://learning.oreilly.com/library/view/ai-fairness/9781492077664/) `Report` `Fairness`
- Practical Fairness ([Nielsen, A., 2021](https://learning.oreilly.com/library/view/practical-fairness/9781492075721/)) `Fairness`
- Hands-On Explainable AI (XAI) with Python ([Rothman, D., 2020](https://www.packtpub.com/product/hands-on-explainable-ai-xai-with-python/9781800208131)) `Explainability`
- AI and the Law ([Kilroy, K., 2021](https://learning.oreilly.com/library/view/ai-and-the/9781492091837/)) `Report` `Trust` `Law`
- Responsible Machine Learning ([Hall, P., Gill, N., Cox, B., 2020](https://learning.oreilly.com/library/view/responsible-machine-learning/9781492090878/)) `Report` `Law`  `Compliance` `Safety` `Privacy` 
- [Privacy-Preserving Machine Learning](https://www.manning.com/books/privacy-preserving-machine-learning)
- [Human-In-The-Loop Machine Learning: Active Learning and Annotation for Human-Centered AI](https://www.manning.com/books/human-in-the-loop-machine-learning)
- [Interpretable Machine Learning With Python: Learn to Build Interpretable High-Performance Models With Hands-On Real-World Examples](https://www.packtpub.com/product/interpretable-machine-learning-with-python/9781800203907)
- Responsible AI ([Hall, P., Chowdhury, R., 2023](https://learning.oreilly.com/library/view/responsible-ai/9781098102425/)) `Governance` `Safety` `Drift`
- Marcus, G., and Davis, E. (2019). **Rebooting AI: Building artificial intelligence we can trust**. Vintage. [Book](https://www.penguinrandomhouse.com/books/603982/rebooting-ai-by-gary-marcus-and-ernest-davis/)
- Marcus, G. F. (2024). **Taming Silicon Valley: How We Can Ensure That AI Works for Us**. MIT Press. [Book](https://mitpress.mit.edu/9780262551069/taming-silicon-valley/)
- Yampolskiy, R. V. (2024) **AI: Unexplainable, Unpredictable, Uncontrollable**. 2024. CRC Press  [Book](https://mitpressbookstore.mit.edu/book/9781032576275)

## Code of Ethics

This section features a curated selection of code of ethics.

- [ACS Code of Professional Conduct](https://www.acs.org.au/content/dam/acs/rules-and-regulations/Code-of-Professional-Conduct_v2.1.pdf) by Australian ICT (Information and Communication Technology)
- [Association for Computer Machinery's Code of Ethics and Professional Conduct](https://www.acm.org/code-of-ethics)
- [IEEE Global Initiative for Ethical Considerations in Artificial Intelligence (AI) and Autonomous Systems (AS)](https://ethicsinaction.ieee.org/)
- [ISO/IEC's Standards for Artificial Intelligence](https://www.iso.org/committee/6794475/x/catalogue/)
- [UNESCO's AI ethics: the Recommendation on the Ethics of Artificial Intelligence](https://www.unesco.org/en/artificial-intelligence/recommendation-ethics)

## Courses

This section features a curated selection of open courses focused on Responsible AI, AI Ethics, AI Safety and other related topics. The classes range from introductory courses on data ethics to specialized training in AI Safety.

| Course  | Organization | Description | Topic | 
| ------------- | ------------- | ------------- |------------- |
| [AGI Strategy](https://bluedot.org/courses/agi-strategy) | BlueDot Impact | A course abour AGI to understand to understand the race, the risks, and how you can make a difference. | AGI Strategy |
| [AI Alignment](https://bluedot.org/courses/alignment) | BlueDot Impact | A course designed to introduce the key concepts in AI safety and alignment.  | AI Alignment, AI Safety  |
| [AI Ethics](https://www.turingcollege.com/ai-ethics) | Turing College | This course is part of the [DIVERSIFAIR](https://diversifair-project.eu) project, an EU-backed initiative created to help professionals build ethical AI that’s fair, transparent, and accountable — not just technically accurate. | AI Ethics, Fairness |
| [AI Ethics & Governance (AEG)](https://alan-turing-institute.github.io/turing-commons/skills-tracks/aeg/index.html) | The Alan Turing Institute | This course is designed to help you understand the fundamentals of AI Ethics and Governance. | AI Ethics, AI Governance |
| [AI Governance](https://governance.aicareer.pro) | AI Career Pro | A series of courses that teach the practical capabilities missing from AI governance education — not just theory, but how to actually build AI inventories, perform algorithmic assessments, design meaningful human oversight, and make the business case that secures resources. | AI Governance |
| [AI Governance](https://bluedot.org/courses/governance) | BlueDot Impact | A course designed to Examine the risks posed by advanced AI systems, standards and regulations to address them, and foreign policy approaches. | AI Governance |
| [AI Policy Clinic](https://www.caidp.org/global-academic-network/ai-policy-clinic/) | Center for AI and Digital Policy | The Center has launched a comprehensive certification program for AI Policy. | AI Governance |
| [AI Safety, Ethics and Society](https://www.aisafetybook.com/virtual-course) | Center for AI Safety | A course aims to provide a comprehensive introduction to how current AI systems work, why many experts are concerned that continued advances in AI may pose severe societal-scale risks, and how society can manage and mitigate these risks. | AI Safety, AI Ethics, AI Governance |
| [AI Security and Governance](https://education.securiti.ai/certifications/ai-governance/)  | Securiti  | This certification covers core concepts in generative AI, global AI laws, compliance obligations, AI risk management, and AI governance frameworks that ensure responsible innovation. | AI Security, AI Governance |
| [CS 120 Introduction to AI Safety](https://web.stanford.edu/class/cs120/) | Standford |  What is safe AI, and how do we make it? CS120 explores this question, focusing on the technical challenges of creating reliable, ethical, and aligned AI systems. | AI Safety |
| [CS 2881 AI Safety](https://boazbk.github.io/mltheoryseminar/)  | Harvard University  |  This course introduces challenges in alignment and safety of artificial intelligence. | AI Safety |
| [CS 294-131: Trustworthy Deep Learning](https://berkeley-deep-learning.github.io/cs294-131-s19/) | Berkeley University  |  This course helps to develop a deeper understanding of deep learning and explore new research directions and applications of AI/deep learning and privacy/security. | Explainability, Privacy, Security |
| [CIS 4230/5230 - Ethical Algorithm Design](https://www.cis.upenn.edu/~mkearns/teaching/EADSpring24/) | University of Pennsylvania | This course is about the social and human problems that can arise from algorithms, AI and machine learning, and how we might design these technologies to be "better behaved" in the first place. | AI Safety, Responsible AI |
| [CS 594 - Causal Inference and Learning](https://www.cs.uic.edu/~elena/courses/fall19/cs594cil.html)  | University of Illinois at Chicago | The goal of the course on Causal is to introduce students to methodologies and algorithms for causal reasoning and connect various aspects of causal inference, including methods developed within computer science, statistics, and economics. | Causal Inference |
| [CS 7880 - Rigorous Approaches to Data Privacy](https://www.khoury.northeastern.edu/home/jullman/cs7880s17/syllabus.html) | Northeastern University | This course covers the theory of differential privacy, its application, and its connections to other areas of computer science, covering roughly the state-of-the-art in the field. | Data Privacy |
| [CS 860 - Algorithms for Private Data Analysis](http://www.gautamkamath.com/courses/CS860-fa2022.html)  | University of Waterloo | This course is on algorithms for differentially private analysis of data. | Data Privacy |
| [Data Justice (DJ)](https://alan-turing-institute.github.io/turing-commons/skills-tracks/dj/index.html) | The Alan Turing Institute | A course that explores the emerging movement of data justice, which seeks to apply a social justice-oriented approach to examining the range of social, political, and material concerns arising within our increasingly datafied society | Ethics, Data Justice |
| [The EU AI Act, Explained](https://lillytechsystems.com/ai-school/eu-ai-act/) | AI School (Lilly Tech Systems) | A free, plain-English course on the EU AI Act: the four risk tiers, prohibited practices, high-risk obligations, general-purpose AI rules, the 2025-2027 timeline, and a step-by-step compliance playbook. | AI Governance, AI Regulation |
| [Explainable Artificial Intelligence](https://interpretable-ml-class.github.io) | Harvard University | This course aims to familiarize students with the recent advances in the emerging field of eXplainable Artificial Intelligence (XAI) | Explainability, Interpretability |
| [Future of AI](https://bluedot.org/courses/future-of-ai)  | BlueDot Impact | A course to understand AI's impact and be part of the conversation about its future. | AI Fundamentals |
| [Introduction to AI Ethics](https://www.kaggle.com/learn/intro-to-ai-ethics) | Kaggle | A course to explore practical tools to guide the moral design of AI systems. | AI Ethics |
| [Introduction to ML Safety](https://course.mlsafety.org) | Center for AI Safety | A course discusses how researchers can shape the process that will lead to strong AI systems and steer that process in a safer direction. | AI Safety |
| [Introduction to Responsible Machine Learning](https://jphall663.github.io/GWU_rml/) | The George Washington University | Materials for a technical, nuts-and-bolts course about increasing transparency, fairness, robustness, and security in machine learning. | Responsible AI |
| [LLM evaluation](https://nebius-academy.github.io/knowledge-base/evaluation-1-basics/) | Nebius Academy, Evidently | A course about LLM evaluation using Evidently. | AI Safety, LLM Evaluation |
| [Machine Learning Explainability](https://www.kaggle.com/learn/machine-learning-explainability) | Kaggle | A course to extract human-understandable insights from any model. | Explainability, Interpretability |
| [Machine Learning in Production (17-445/17-645/17-745) / AI Engineering (11-695)](https://mlip-cmu.github.io/s2025/) | Carnegie Mellon University | A course that covers how to build, deploy, assure, and maintain software products with machine-learned models. | MLOps, Responsible AI |
| [MATS](https://www.matsprogram.org/program) | MATS Research | The main goal of the course is to help scholars develop as AI alignment researchers. | AI Alignment, AI Safety |
| [Modern-Day Oracles or Bullshit Machines?](https://thebullshitmachines.com/instructor-guide/index.html) | Bergstrom, C. T., & West, J. D. | A course about how data and statistical analysis — the keystones of scientific reasoning — can be abused to mislead people. | Ethics |
| [Practical Data Ethics](https://ethics.fast.ai) | Fast.ai | A course focus on topics that are both urgent and practical. | Data Ethics |
| [Public Engagement of Data Science and AI (PED)](https://alan-turing-institute.github.io/turing-commons/skills-tracks/ped/index.html) | The Alan Turing Institute | A course is designed to help you understand the practical and ethical value of public engagement with data science and AI. | Ethics |
| [Responsible AI](https://alltechishuman.org/rai-courses) | All Tech is Human | This series of short courses, which can be completed in just a few hours, offers a foundational understanding of Responsible AI. | Responsible AI |
| [Responsible Research and Innovation (RRI)](https://alan-turing-institute.github.io/turing-commons/skills-tracks/rri/index.html) | The Alan Turing Institute | This course explores what it means to take (individual and collective) responsibility for (and over) the processes and outcomes of research and innovation in data science and AI. | Responsible AI |

## Data Sets

This section features a curated selection of data sets.

- [Common Corpus](https://huggingface.co/collections/PleIAs/common-corpus-65d46e3ea3980fdcd66a5613)
- [An ImageNet replacement for self-supervised pretraining without humans](https://www.robots.ox.ac.uk/~vgg/research/pass/)
- [Huggingface Data Sets](https://huggingface.co/datasets)
- [The Stack](https://www.bigcode-project.org/docs/about/the-stack/)
- [Open Ethics Data Passport](https://openethics.ai/oedp/) `Open Ethics`
- [EU AI Act Obligation-to-Evidence Dataset](https://github.com/Kroniquedubaboo/eu-ai-act-obligation-evidence-dataset) `CC BY 4.0`
- [Agency AI Policy Library](https://bigpipe.agency/agency-ai-policies) `CC BY 4.0`
- [AI Obligations Registry](https://aibusinesscore.com/en/registry) `CC BY 4.0`
- [Australian SMB AI Automation & Privacy Act APP 1.7-1.9 Benchmark (2026)](https://github.com/jeremy665/au-smb-ai-automation-benchmark-2026) `CC BY 4.0`

If you are looking for public data sets for your project, this is a [curated collection](https://github.com/awesomedata/awesome-public-datasets).

## Databases

This section features a curated selection of databases focused on tracking incidents, issues, litigations, vulnerabilities and Ai for good initiatives.

### (AI) Incidents Trackers

| Tracker | Paper | Organization/Creator | Description | Topic | 
| ------------- | ------------- | ------------- | ------------- | ------------- |
| [AI for Good Lab](https://microsoft.github.io/aiforgoodlab/) | N/A | Microsoft | An open source database of assets for social and environmental good. | AI for Good |
| [AI Hallucination Cases](https://www.damiencharlotin.com/hallucinations/) | N/A | Damien Charlotin | This database tracks legal decisions1  in cases where generative AI produced hallucinated content – typically fake citations, but also other types of arguments. | Deepfakes, Misinformation |
| [AI Risk Repository](https://airisk.mit.edu) | [The AI Risk Repository: A Comprehensive Meta-Review, Database, and Taxonomy of Risks From Artificial Intelligence](https://arxiv.org/abs/2408.12622) | MIT | A comprehensive living database of over 1600 AI risks categorized by their cause and risk domain. | AI Risk |
| [Deployer AI Risk Register (DARR)](https://www.airiskdeployer.org) | [Zenodo](https://doi.org/10.5281/zenodo.21223592) | MindXO | Canonical AI risks for organizations that deploy AI systems, consolidated from the MIT AI Risk Repository and crosswalked to ISO/IEC 42001, the EU AI Act, and MITRE ATLAS. Open data (CC BY 4.0); [source on GitHub](https://github.com/Myr-Aya/darr-deployer-ai-risk-register). | AI Risk |
| [Lumiary](https://lumiary.ai/cases) | N/A | Lumiary | Sourced case studies of real enterprise generative-AI deployments, failures included. Every figure links to its named source, and the evidence standard is published on the [methodology page](https://lumiary.ai/methodology). | AI Deployments |
| [Orca AI Incident Archive](https://github.com/Continuum-AI-Corp/Orca-AI-Incident-Archive) | N/A | Continuum AI | An open database of real-world AI agent security incidents: 354 records from 2025 onward, each with at least one primary source, and each flagged for whether harm to a victim was confirmed (`real_harm`) and whether AI involvement is confirmed, disputed or unverified (`ai_involvement`), so demonstrations are kept apart from actual damage. Also covers agent-specific policy and regulation. Open data (CC BY 4.0), with JSON/CSV exports. | AI Agents, AI Security |
| [Political Deepfakes Incidents Database](https://airtable.com/appOU03dlKuBdbmty/shrEkrIYINbrcKQ3z/tbleGYjNLn2D4Xfzs) | [Merging AI Incidents Research with Political Misinformation Research: Introducing the Political Deepfakes Incidents Database](https://arxiv.org/abs/2409.15319) | Purdue University | A collection of politically-salient deepfakes, encompassing synthetically-created videos, images, and less-sophisticated `cheapfakes.' | Deepfakes |

This section is under review and the rest of entries will be added to the table with extended information. 

- [AI Risk Database](https://airisk.io/) `MITRE`
- [AIAAIC](https://www.aiaaic.org/)
- [AI Harm Map](https://ethicalaialliance.org/ai-harm-map) `Ethical AI Alliance`
- [AI Incident Database](https://incidentdatabase.ai) 
- [AI Incident Tracker](https://airisk.mit.edu/ai-incident-tracker) `MIT`
- [AI Vulnerability Database (AVID)](https://avidml.org/)
- [George Washington University Law School's AI Litigation Database](https://blogs.gwu.edu/law-eti/ai-litigation-database/)
- [OECD AI Incidents Monitor](https://oecd.ai/en/incidents)
- [Verica Open Incident Database (VOID)](https://www.thevoid.community/)

### Cybersecurity 

- [CVE](https://www.cve.org)
- [European Union Vulnerability Database](https://euvd.enisa.europa.eu) `Enisa`
- [GCVE: Global CVE Allocation System](https://gcve.eu)
- [MITRE Atlas](https://atlas.mitre.org)

## Frameworks

- [A Framework for Ethical Decision Making](https://www.scu.edu/ethics/ethics-resources/a-framework-for-ethical-decision-making/) `Markkula Center for Applied Ethics`
- [Agent Manifest](https://agent-manifest-spec.org/) `Hernán Alfredo Capucci`
- [Data Ethics Canvas](https://theodi.org/insights/tools/the-data-ethics-canvas-2021/) `Open Data Institute`
- [Deon](https://deon.drivendata.org) `Python` `Drivendata`
- [Ethics & Algorithms Toolkit](http://ethicstoolkit.ai)
- [Open Ethics Transparency Protocol (OETP)](https://openethics.ai/oetp/) `Open Ethics`
- [RAI Toolkit](https://rai.tradewindai.com) `US Department of Defense`
- [AOGF — Agent Operations Governance Framework](https://github.com/AMPM-AIOPS-HQ/agent-operations-governance-framework) `AI agents` `AmPm AiOps`

## Institutes

This section features a curated selection of institutes that research about Responsible AI and related topics.

### AI Safety Institutes (or equivalent)

- [Beijing AISI](https://beijing.ai-safety-and-governance.institute) `China`
- [Canada AISI](https://ised-isde.canada.ca/site/ised/en/canadian-artificial-intelligence-safety-institute) `Canada`
- [China AI Development and Safety Network](https://ai-development-and-safety-network.cn) `China`
- [EU AI Office](https://digital-strategy.ec.europa.eu/en/policies/ai-office) `Europe`
- [Korea AISI](https://www.aisi.re.kr/kor) `South Korea`
- [Singapore AISI](https://www.ntu.edu.sg/dtc) `Singapore`

### AI Security Institute

- [UK AISI](https://www.aisi.gov.uk) `United Kingdom`

**[Japan AISI](https://aisi.go.jp)**

| Code | Title | Description | Status | Source |
|---|---|---|---|---|
| AI Safety Evaluation v1.10 | A guide to red teaming techniques for AI safety | Presents basic concepts that those involved in the development and provision of AI systems can refer to when conducting AI Safety evaluations | Published | [Source](https://aisi.go.jp/assets/pdf/ai_safety_eval_v1.10_en.pdf) |
| AI Safety RT v1.10 | Guide to Red Teaming Methodology on AI Safety | Intended to help developers and providers of AI systems to evaluate the basic considerations of red teaming methodologies for AI systems from the viewpoint of attackers | Published | [Source](https://aisi.go.jp/assets/pdf/E1_ai_safety_RT_v1.10_en.pdf) |
| Data Quality Management v1.0.0 | A guide about Data Quality linked to AI Safety | Intended to help developers and providers of AI systems to adopt data quality management practices | Published | [Source](https://aisi.go.jp/assets/pdf/250331_Data_quality_management_guidebook.pdf) |
| AI Business Guidelines v1.1.0 | A guide for organizations to adopt agile AI  Governance | Intended to help all the stakeholders in an organization to adopt voluntary agile AI Governance practices | Published | [Source](https://www-meti-go-jp.translate.goog/shingikai/mono_info_service/ai_shakai_jisso/20240419_report.html?_x_tr_sl=auto&_x_tr_tl=en&_x_tr_hl=es) |
| Known Attacks and Their Impacts on AI Systems (March 2025) | Known Attacks and Their Impacts on AI Systems | An accessible overview of adversarial attacks unique to predictive and generative AI systems| Published |[Source 1](https://aisi.go.jp/assets/pdf/Known_Attacks_and_Their_Impacts_on_AI_Systems_EN.pdf), [Source 2](https://arxiv.org/abs/2506.23296) |

**[US CAISI](https://www.nist.gov/caisi)**

| Code | Title   |  Description | Status  | Source |
|---|---|---|---|---|
| NIST AI 800-1 | Managing Misuse Risk for Dual-Use Foundation Models | Outlines voluntary best practices for identifying, measuring, and mitigating risks to public safety and national security across the AI lifecycle | Draft (second Version) | [Source](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.800-1.ipd2.pdf) |

### Responsible AI Institutes

 - [Canadian Centre for Responsible AI Governance](https://www.ccraig.ca)
 - [IBGIA - Instituto Brasileiro de Governança em IA](https://ibgia.org) - Brazilian nonprofit institute for AI governance, compliance, ethics, and regulation. `Brazil`

### Research Institutes

- [Ada Lovelace Institute](https://www.adalovelaceinstitute.org/) `United Kingdom`   
- [Centre pour la Securité de l'IA, CeSIA](https://www.securite-ia.fr) `France`
- [European Centre for Algorithmic Transparency](https://algorithmic-transparency.ec.europa.eu/index_en)
- [Center for Human-Compatible AI](https://humancompatible.ai) `UC Berkeley` `United States of America`
- [Center for Responsible AI](https://airesponsibly.com/) `New York University` `United States of America`
- [Montreal AI Ethics Institute](https://montrealethics.ai/) `Canada`
- [Munich Center for Technology in Society (IEAI)](https://ieai.mcts.tum.de/) `TUM School of Social Sciences and Technology` `Germany`
- [National AI Centre's Responsible AI Network](https://www.industry.gov.au/science-technology-and-innovation/technology/national-artificial-intelligence-centre) `Australia` 
- [Open Data Institute](https://theodi.org/) `United Kingdom`
- [Stanford University Human-Centered Artificial Intelligence (HAI)](https://hai.stanford.edu) `United States of America`
- [The Institute for Ethical AI & Machine Learning](https://ethical.institute/)
- [UNESCO Chair in AI Ethics & Governance](https://www.ie.edu/unesco-chair-in-ai-ethics-and-governance/) `IE University` `Spain`
- [University of Oxford Institute for Ethics in AI](https://www.oxford-aiethics.ox.ac.uk/) `University of Oxford` `United Kingdom`
- [Australian Government-funded AI Adopt Centres](https://www.industry.gov.au/news/be-part-ai-revolution-ai-adopt-centres):
  - [ARM Hub AI Adopt Centre](https://aiadopt.ai)
  - [Australian Regional AI Network (ARAIN)](https://arain.com.au)
  - [SAAM (Safe AI Adoption Model)](https://www.saam.com.au)
  - [SMEC AI (Small to Medium Enterprise Centre of Artificial Intelligence)](https://smecai.au)
- [Future of Life Institute](https://futureoflife.org/): Focused on reducing existential risks, this institute brings together experts to ensure AI benefits humanity.
- [International Panel on the Information Environment](https://www.ipei.org/): A global network of scholars and practitioners working to improve public understanding of our evolving information landscape, including the role of AI.
- [Center for AI Safety](https://www.centerforaisafety.org/): This organization researches the challenges of AI safety and develops strategies to mitigate potential risks in AI development.
- [Distributed AI Research Institute -DAIR-](https://www.dair.ai/): DAIR advocates for decentralized and transparent AI research, emphasizing open collaboration for safe technological progress.
- [International Association for Safe and Ethical AI](https://iasafe.ai/): Dedicated to advancing safe and ethical AI practices, this association provides a platform for stakeholders to share guidelines and best practices.
- [Partnership on AI](https://www.partnershiponai.org/): Bringing together industry, academia, and civil society, this partnership promotes responsible AI development and broad benefits for all.
- [AI Now Institute](https://ainowinstitute.org/): An interdisciplinary research center that examines the social implications of AI and advocates for greater accountability in AI systems.
- [Centre for the Governance of AI](https://www.governance.ai/): Based at the University of Oxford, this centre researches policy and governance frameworks to manage the challenges of AI technologies.
- [Future of Humanity Institute](https://www.fhi.ox.ac.uk/): An interdisciplinary research center that explores global challenges and the long-term impacts of AI on society and humanity.
- [Machine Intelligence Research Institute -MIRI-](https://intelligence.org/): MIRI focuses on developing theoretical tools to ensure that advanced AI systems are aligned with human values and remain safe.

## Maturity Models

This section features a curated selection of maturity models that can help organizations to adopt AI in a responsible way.

### AI Governance

- [The AIGA AI Governance Framework](https://ai-governance.eu)

### Ethics

- [Open Ethics Maturity Model](https://openethics.ai/oemm/) `Open Ethics`

### Responsible AI

- [The GSMA Responsible AI Maturity Roadmap](https://www.gsma.com/solutions-and-impact/connectivity-for-good/external-affairs/responsible-ai/)

## Newsletters

This section features a curated selection of newsletters that keep you informed about this domain.

- [AI Frontiers](https://www.ai-frontiers.org/) `Center for AI Safety`
- [AI Policy Perspectives](https://www.aipolicyperspectives.com)
- [AI Policy Weekly](https://aipolicyus.substack.com)
- [AI Safety in China](https://aisafetychina.substack.com)
- [AI Safety Newsletter](https://newsletter.safe.ai) `Center for AI Safety`
- [AI Snake Oil](https://www.aisnakeoil.com)
- [Audaria](https://audaria.fr)
- [Import AI](importai.substack.com)
- [Marcus on AI](https://garymarcus.substack.com)
- [ML Safety Newsletter](https://newsletter.mlsafety.org)
- [Navigating AI Risks](https://www.navigatingrisks.ai)
- [One Useful Thing](https://www.oneusefulthing.org)
- [The AI Ethics Brief](https://brief.montrealethics.ai)
- [The AI Evaluation Substack](https://aievaluation.substack.com)
- [The EU AI Act Newsletter](https://artificialintelligenceact.substack.com)
- [The Machine Learning Engineer](https://ethical.institute/mle.html)
- [Turing Post](https://www.turingpost.com)

## Principles

This section features a curated selection of Responsible AI principles adopted by several organizations. _Note: some publication dates may not be accurate._

| Company      | Document | Year |
| ------------- | ------------- | ------------- |
| Allianz | [Principles for a responsible usage of AI](https://www.allianz.com/en/about-us/strategy-values/data-ethics-and-responsible-ai.html) | 2022 |
| Capgemini | [Code of Ethics]([https://ethical.institute/principles.html](https://www.capgemini.com/about-us/management-and-governance/policies/code-of-ethics-for-ai/)) | 2024 |
| Deutsche Telekom | [Guidelines for Artificial Intelligence](https://www.telekom.com/en/company/digital-responsibility/details/artificial-intelligence-ai-guideline-524366) | 2018 |
| European Commission | [Guidelines for Trustworthy AI](https://www.europarl.europa.eu/cmsdata/196377/AI%20HLEG_Ethics%20Guidelines%20for%20Trustworthy%20AI.pdf) | 2019 |
| Future of Life Institute | [Asilomar AI principles](https://futureoflife.org/open-letter/ai-principles/) | 2017 |
| Google | [AI Principles](https://ai.google/principles/) | 2019 |
| IEEE | [Ethically Aligned Design](https://sagroups.ieee.org/global-initiative/wp-content/uploads/sites/542/2023/01/ead1e.pdf) | 2023 |
| Logitech | [Principles for Responsible AI](https://www.logitech.com/content/dam/logitech/en/principles/responsible-ai-principles.pdf) | 2024 | 
| Microsoft | [AI Principles](https://www.microsoft.com/en-us/ai/principles-and-approach) | 2022 |
| OECD | [AI principles](https://oecd.ai/en/ai-principles) | 2019 |
| Telefonica | [AI Principles](https://www.microsoft.com/en-us/ai/principles-and-approach) | 2018 |
| The Institute for Ethical AI & Machine Learning | [The Responsible Machine Learning Principles](https://ethical.institute/principles.html) | 2018 |

Additional:

- [FAIR Principles](https://www.go-fair.org/fair-principles/) `Findability` `Accessibility` `Interoperability` `Reuse`
- [The CARE Principles for Indigenous Data Governance](https://www.gida-global.org/care) `Data Governance`
- [The First Nations Principles of OCAP](https://fnigc.ca/ocap-training/) `Data Governance`

If you want to read on how to move from AI principles to commitments, we recommend hte article ['Getting from commitment to content in AI and data ethics: Justice and explainability'](https://www.atlanticcouncil.org/in-depth-research-reports/report/specifying-normative-content/).

## Podcasts

This section features podcasts that offer insightful commentary and explanations on Responsible AI, AI Governance, AI Safety, AI Alignment and Machine Learning Interpretability.

| Podcast | Description | Creator |
|----|-----|------|
| [AI Frontiers](https://podcasts.apple.com/gb/podcast/ai-frontiers/id1806906344) | A space for expert dialogue about the impact of AI. | Center for AI Safety |
| [AI Safety Fundamentals](https://podcasts.apple.com/gb/podcast/ai-safety-fundamentals/id1687830086) | Listen to the Bluedot Impact courses content | BlueDot Impact |
| [AI Safety Newsletter](https://podcasts.apple.com/gb/podcast/ai-safety-newsletter/id1702875110) | Narrations of the newsletter. | Center for AI Safety |
| [Me, Myself and AI](https://podcasts.apple.com/gb/podcast/me-myself-and-ai/id1533115958) | Interviews with experts | MIT Sloan Management Review |
| [Practical AI](https://practicalai.fm) | Practical AI is a show in which technology professionals, business people, students, enthusiasts, and expert guests engage in lively discussions about Artificial Intelligence and related topics. | Chris Benson |

## Regulations

This section features a curated selection of regulations.

### Definition

**What are regulations?**

Regulations are requirements established by governments.

### Interesting resources

- [AI Law Radar](https://ailawradar.com)
- [AI Regulations Tracker](https://regulations.ai/regulations/tracker)
- [Data Protection and Privacy Legislation Worldwide](https://unctad.org/page/data-protection-and-privacy-legislation-worldwide) `UNCTAD`
- [Data Protection Laws of the Word](https://www.dlapiperdataprotection.com) `DLAPiper`
- [Digital Policy Alert](https://digitalpolicyalert.org/analysis)
- [ETO Agora](https://agora.eto.tech) `CSET`
- [GAIIN: The Global AI Initiatives Navigator](https://oecd.ai/en/dashboards/overview) `OECD`
- [GDPR Comparison](https://www.activemind.legal/law/)
- [Global AI Regulation](https://global-ai-regulations.glitch.me)
- [INTERACTIVE MAPPING OF THE AI REGULATION LANDSCAPE](https://diversifair-project.eu/courses/interactive-mapping-of-ai-regulation-landscape/) `DiversiFair`
- [Policy Database](https://aistandardshub.org/policy-and-strategy-search/) `AI Standards Hub`
- [SEA Observatory](https://seaobservatory.com) `AI Safety Asia`
- [SCL Artificial Intelligence Contractual Clauses](https://www.scl.org/wp-content/uploads/2024/02/AI-Clauses-Project-October-2023-final-1.pdf)

### Australia 🇦🇺

- [AI and ESG](https://www.industry.gov.au/publications/ai-and-esg)
- [Artificial intelligence impact assessment tool](https://www.digital.gov.au/ai/impact-assessment-tool)
- [National framework for the assurance of artificial intelligence in government](https://www.finance.gov.au/government/public-data/data-and-digital-ministers-meeting/national-framework-assurance-artificial-intelligence-government)
- [The AI Impact Navigator](https://www.industry.gov.au/publications/ai-impact-navigator)
- [Voluntary AI Safety Standard](https://www.industry.gov.au/publications/voluntary-ai-safety-standard)

Additionally, we recommend this [comprehensive, community-maintained index of Australian AI Security standards, policies, frameworks, and guidance](https://github.com/Benjamin-KY/Australian-AI-Security).

### Canada 🇨🇦

- [Awesome OSFI](https://github.com/dwaynewyj/awesome-osfi) `MINERVA` - A curated list of guidelines, letters, bulletins and reports from Canada's financial regulator (OSFI), with its AI and model risk guidance in a section of its own.
- [Algorithmic Impact Assessment tool](https://www.canada.ca/en/government/system/digital-government/digital-government-innovations/responsible-use-ai/algorithmic-impact-assessment.html)
- [Directive on Automated Decision-Making](https://www.tbs-sct.gc.ca/pol/doc-eng.aspx?id=32592)
- [Directive on Privacy Practices](https://www.tbs-sct.canada.ca/pol/doc-eng.aspx?id=18309)
- [Directive on Security Management](https://www.tbs-sct.canada.ca/pol/doc-eng.aspx?id=32611)
- [Directive on Service and Digital](https://www.tbs-sct.canada.ca/pol/doc-eng.aspx?id=32601)
- [Policy on Government Security](https://www.tbs-sct.canada.ca/pol/doc-eng.aspx?id=16578)
- [Policy on Service and Digital](https://www.tbs-sct.canada.ca/pol/doc-eng.aspx?id=32603)
- [Privacy Act](https://laws-lois.justice.gc.ca/eng/ACTS/P-21/)
- [Pan-Canadian Artificial Intelligence Strategy](https://ised-isde.canada.ca/site/ai-strategy/en)
- [Artificial Intelligence and Data Act](https://ised-isde.canada.ca/site/innovation-better-canada/en/artificial-intelligence-and-data-act-aida-companion-document) (Bill C-27)
- [Voluntary Code of Conduct on the Responsible Development and Management of Advanced Generative AI Systems](https://ised-isde.canada.ca/site/ised/en/voluntary-code-conduct-responsible-development-and-management-advanced-generative-ai-systems)
- [Guidelines for secure AI system development](https://www.cyber.gc.ca/en/news-events/guidelines-secure-ai-system-development)

### China 🇨🇳

- [Chinese AI Governance Documents](https://airtable.com/appwGTl7Auvtwtoga/shrc5OzekCZKw5OJH/tbl35IgyBt2e2dHVt/viwnNAwqZt84d9hDZ?blocks=hide)

### European Union 🇪🇺

Short Name | Code | Description | Status | Website | Legal text
---|---|---|---|---|---
Cyber Resilience Act (CRA) - horizontal cybersecurity requirements for products with digital elements | 2022/0272(COD)| It introduces mandatory cybersecurity requirements for hardware and software products, throughout their whole lifecycle. | Proposal | [Website](https://digital-strategy.ec.europa.eu/en/policies/cyber-resilience-act) |[Source](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=OJ%3AL_202402847)
Data Act | EU/2023/2854 | It enables a fair distribution of the value of data by establishing clear and fair rules for accessing and using data within the European data economy. | Published | [Website](https://digital-strategy.ec.europa.eu/en/policies/data-act)| [Source](https://eur-lex.europa.eu/eli/reg/2023/2854)
Data Governance Act | EU/2022/868 | It supports the setup and development of Common European Data Spaces in strategic domains, involving both private and public players, in sectors such as health, environment, energy, agriculture, mobility, finance, manufacturing, public administration and skills. | Published | [Website](https://digital-strategy.ec.europa.eu/en/policies/data-governance-act) | [Source](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:32022R0868)
Digital Market Act | EU/2022/1925 | It establishes a set of clearly defined objective criteria to identify “gatekeepers”. Gatekeepers are large digital platforms providing so called core platform services, such as for example online search engines, app stores, messenger services. Gatekeepers will have to comply with the do’s (i.e. obligations) and don’ts (i.e. prohibitions) listed in the DMA. | Published | [Website](https://digital-markets-act.ec.europa.eu/index_en) | [Source](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX%3A32022R1925)
Digital Operational Resilience Act (DORA) | EU/2022/2554  |  IT is a regulation to strengthen the digital resilience of financial entities, and ensures that banks, insurance companies, investment firms and other financial entities can withstand, respond to, and recover from ICT (Information and Communication Technology) disruptions, such as cyberattacks or system failures. | Published | [Website](https://www.eiopa.europa.eu/digital-operational-resilience-act-dora_en) | [Source](https://eur-lex.europa.eu/eli/reg/2022/2554/oj)
Digital Services Act | EU/2022/2026 | It regulates online intermediaries and platforms such as marketplaces, social networks, content-sharing platforms, app stores, and online travel and accommodation platforms. Its main goal is to prevent illegal and harmful activities online and the spread of disinformation. It ensures user safety, protects fundamental rights, and creates a fair and open online platform environment. | Published | [Website](https://commission.europa.eu/strategy-and-policy/priorities-2019-2024/europe-fit-digital-age/digital-services-act_en) | [Source](https://eur-lex.europa.eu/legal-content/EN/TXT/?toc=OJ%3AL%3A2022%3A277%3ATOC&uri=uriserv%3AOJ.L_.2022.277.01.0001.01.ENG)
DMS Directive | EU/2019/790 | It is intended to ensure a well-functioning marketplace for copyright. | Published | [Website](https://digital-strategy.ec.europa.eu/en/policies/copyright-legislation) | [Source](https://eur-lex.europa.eu/eli/dir/2019/790/oj)
Energy Efficiency Directive | EU/2023/1791 | It establishes ‘energy efficiency first’ as a fundamental principle of EU energy policy, giving it legal-standing for the first time. In practical terms, this means that energy efficiency must be considered by EU countries in all relevant policy and major investment decisions taken in the energy and non-energy sectors. | Published | [Website](https://energy.ec.europa.eu/topics/energy-efficiency/energy-efficiency-targets-directive-and-rules/energy-efficiency-directive_en) | [Source](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=OJ%3AJOL_2023_231_R_0001&qid=1695186598766)
EU AI ACT | EU/2024/1689 | It assigns applications of AI to three risk categories. First, applications and systems that create an unacceptable risk are banned. Second, high-risk applications are subject to specific legal requirements. Lastly, applications not explicitly banned or listed as high-risk are largely left unregulated. | Published | [Website](https://artificialintelligenceact.eu) | [Source](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=OJ:L_202401689)
General Data Protection Regulation (GDPR) | EU/2016/679 | It strengthens individuals' fundamental rights in the digital age and facilitate business by clarifying rules for companies and public bodies in the digital single market. | Published | [Website](https://gdpr.eu/) | [Source](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=celex%3A32016R0679)
NIS2 Directive | EU/2022/2555 |It provides legal measures to boost the overall level of cybersecurity in the EU by ensuring preparedness, cooperation and security cultere across the Member States. | Published | [Website](https://digital-strategy.ec.europa.eu/en/policies/nis2-directive) | [Source](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX%3A32022L2555)

Additionally,

- [AI Act complaints tool](https://digital-strategy.ec.europa.eu/en/policies/ai-act-complaints-tool)
- [AI Act Whistleblower Tool](https://ai-act-whistleblower.integrityline.app)
- [Hiroshima Process International Guiding Principles for Advanced AI system](https://digital-strategy.ec.europa.eu/en/library/hiroshima-process-international-guiding-principles-advanced-ai-system)

### India 🇮🇳

- [IT Amendment Rules, 2026](https://www.meity.gov.in/static/uploads/2026/02/550681ab908f8afb135b0ad42816a1c9.pdf)
- [The Digital Personal Data Protection (DPDP) Act](https://static.pib.gov.in/WriteReadData/specificdocs/documents/2025/nov/doc20251117695301.pdf)
- [The National Strategy for Artificial Intelligence](https://www.niti.gov.in/sites/default/files/2023-03/National-Strategy-for-Artificial-Intelligence.pdf)
- [The Principles for Responsible AI](https://www.niti.gov.in/sites/default/files/2021-02/Responsible-AI-22022021.pdf)

### Malaysia 🇲🇾

- [AI Action Plan](https://ai.gov.my/aiactionplan2030/)
- [Voluntary Artificial Intelligence (AI) Code Of Ethics (AICE)](https://ai.gov.my/governance/ai-code-of-ethics-aice/)

### Singapore 🇸🇬

- [Singapore’s Approach to AI Governance - Verify](https://www.pdpc.gov.sg/help-and-resources/2020/01/model-ai-governance-framework)
- [Personal Data Protection Act 2012](https://sso.agc.gov.sg/Act/PDPA2012)
- [Protection From Online Falsehoods and Manipulation Act 2019](https://sso.agc.gov.sg/Acts-Supp/18-2019/Published/20190625?DocDate=20190625)

### South Korea 🇰🇷

- [AI Basic Act](https://artificialintelligenceact.kr)

### United Arab Emirates 🇦🇪

- [AI Principles & Ethics/Ethical AI Toolkit](https://www.digitaldubai.ae/docs/default-source/ai-principles-resources/ai-ethics.pdf)

### United States 🇺🇸

- State laws: California ([CCPA](https://www.oag.ca.gov/privacy/ccpa) and its amendment, [CPRA](https://leginfo.legislature.ca.gov/faces/billTextClient.xhtml?bill_id=202120220AB1490)), and [SB-53 Artificial intelligence models: large developers.](https://leginfo.legislature.ca.gov/faces/billTextClient.xhtml?bill_id=202520260SB53); Virginia ([VCDPA](https://lis.virginia.gov/cgi-bin/legp604.exe?212+sum+HB2307)); Colorado ([ColoPA - Colorado SB21-190](https://leg.colorado.gov/sites/default/files/documents/2021A/bills/2021a_190_rer.pdf) and [SB21-169: Regulation prohibiting unfair discrimination in insurance](https://doi.colorado.gov/for-consumers/sb21-169-protecting-consumers-from-unfair-discrimination-in-insurance-practices)); and New York [NYC Local Law 144: Mandatory bias audits for automated employment decision tools](https://www.nyc.gov/site/dca/about/automated-employment-decision-tools.page).
- [State AI Laws Tracker](https://aiagentsearch.ai/state-ai-laws-tracker.html) `AIAgentSearch.ai` - Free table of U.S. state AI laws in force or enacted, setting out for each law who it covers and what a business deploying AI must do, with every row linked to its official source and re-checked monthly.
- Specific and limited privacy data laws: [HIPAA](https://www.cdc.gov/phlp/publications/topic/hipaa.html), [FCRA](https://www.ftc.gov/enforcement/statutes/fair-credit-reporting-act), [FERPA](https://www.cdc.gov/phlp/publications/topic/ferpa.html), [GLBA](https://www.ftc.gov/tips-advice/business-center/privacy-and-security/gramm-leach-bliley-act), [ECPA](https://bja.ojp.gov/program/it/privacy-civil-liberties/authorities/statutes/1285), [COPPA](https://www.ftc.gov/enforcement/rules/rulemaking-regulatory-reform-proceedings/childrens-online-privacy-protection-rule), [VPPA](https://www.law.cornell.edu/uscode/text/18/2710) and [FTC](https://www.ftc.gov/enforcement/statutes/federal-trade-commission-act).
- [EU-U.S. and Swiss-U.S. Privacy Shield Frameworks](https://www.privacyshield.gov/welcome) - The EU-U.S. and Swiss-U.S. Privacy Shield Frameworks were designed by the U.S. Department of Commerce and the European Commission and Swiss Administration to provide companies on both sides of the Atlantic with a mechanism to comply with data protection requirements when transferring personal data from the European Union and Switzerland to the United States in support of transatlantic commerce.
- [REMOVING BARRIERS TO AMERICAN LEADERSHIP IN ARTIFICIAL INTELLIGENCE](https://www.whitehouse.gov/presidential-actions/2025/01/removing-barriers-to-american-leadership-in-artificial-intelligence/) - Official mandate by the President of the US to position the country at the forefront of AI innovation.
- [Privacy Act of 1974](https://www.justice.gov/opcl/privacy-act-1974) - The privacy act of 1974 which establishes a code of fair information practices that governs the collection, maintenance, use and dissemination of information about individuals that is maintained in systems of records by federal agencies.
- [Privacy Protection Act of 1980](https://epic.org/privacy/ppa/) - The Privacy Protection Act of 1980 protects journalists from being required to turn over to law enforcement any work product and documentary materials, including sources, before it is disseminated to the public.

### Spain 🇪🇸

- [EIDF: guía y casos de uso - Metodología aplicada de la avaluación de impacto sobre los derechos fundamentales en el diseño y desarrollo de la IA-](https://www.dpdenxarxa.cat/pluginfile.php/2468/mod_folder/content/0/CAST-APDcat-281.pdf)
- [Modelo PIO](https://oeiac.cat/es/el-modelo-pio/) `OEIAC`
- [Recursos para el uso de IA](https://aesia.digital.gob.es/es/guias) `AESIA`
- [Registre de sistemes d'intel·ligència artificial i altres algorismes](https://registreia.administraciodigital.gencat.cat/)

## Responsible Scaling Policies

This section features a curated selection of responsible scale policies adopted by AI Labs and organizations developing frontier models.

### Definition

Responsible Scale Policies (RSPs) specify what level of AI capabilities an AI developer is prepared to handle safely with their current protective measures, and conditions under which it would be too dangerous to continue deploying AI systems and/or scaling up AI capabilities until protective measures improve.

### RSP List

- Anthropic: part of [Anthropic’s Transparency Hub](https://www.anthropic.com/transparency/voluntary-commitments))
  - [Version 3.0](https://www-cdn.anthropic.com/e670587677525f28df69b59e5fb4c22cc5461a17.pdf) and [RSP Noncompliance Reporting and
Anti-Retaliation Policy](https://www-cdn.anthropic.com/b7a5629e40b391b2adfb4cc8c0888ac9d6bfddf6/RSP%20Noncompliance%20Reporting%20and%20Anti-Retaliation%20Policy.pdf) (effective February 24, 2026)
  - [Version 2.2](https://www-cdn.anthropic.com/872c653b2d0501d6ab44cf87f43e1dc4853e4d37.pdf) (effective May 14, 2025)
  - [Version 2.1](https://www-cdn.anthropic.com/17310f6d70ae5627f55313ed067afc1a762a4068.pdf) (effective March 31, 2025)
  - [Version 2.0](https://www-cdn.anthropic.com/616dee633636e5bd309cb73aed8622e80fe47839.pdf) (effective October 15, 2024)
  - [Version 1.0](https://www-cdn.anthropic.com/1adf000c8f675958c2ee23805d91aaade1cd4613/responsible-scaling-policy.pdf) (effective September 19, 2023)
- OpenAI: [Preparedness Framework](https://cdn.openai.com/pdf/18a02b5d-6b67-4cec-ab64-68cdfbddebcd/preparedness-framework-v2.pdf). First Published: December, 2025. Last Updated: April, 2025
- Google DeepMind: [Frontier Safety Framework](https://storage.googleapis.com/deepmind-media/gemini/gemini_3_pro_fsf_report.pdf). Version 3. First Published: May, 2024. Last Updated: September, 2025
- Magic: [AGI Readiness Policy](https://magic.dev/agi-readiness-policy). Published: July 2, 2024
- NAVER: [AI Safety Framework](https://clova.ai/en/tech-blog/en-navers-ai-safety-framework-asf). Published: August 7, 2024
- Meta: [Frontier AI Framework](https://ai.meta.com/static-resource/meta-frontier-ai-framework/). Published: February 3, 2025
- G42: [Frontier AI Safety Framework](https://www.g42.ai/application/files/9517/3882/2182/G42_Frontier_Safety_Framework_Publication_Version.pdf). Published: February 6, 2025
- Cohere: [Secure AI Frontier Model Framework](https://cohere.com/security/the-cohere-secure-ai-frontier-model-framework-february-2025.pdf). Published: February 7, 2025
- Microsoft: [Frontier Governance Framework](https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/microsoft/final/en-us/microsoft-brand/documents/Microsoft-Frontier-Governance-Framework.pdf). Published: February 8, 2025
- Amazon: [Frontier Model Safety Framework](https://www.amazon.science/publications/amazons-frontier-model-safety-framework). Published: February 10, 2025
- xAI: [Risk Management Framework](https://data.x.ai/2025-08-20-xai-risk-management-framework.pdf). First Published: February 30, 2025. Last Update: August 20, 2025. 
- Nvidia: [Frontier AI Risk Assessment](https://images.nvidia.com/content/pdf/NVIDIA-Frontier-AI-Risk-Assessment.pdf). Published: February 17, 2025

## Reports

This section features a curated selection of reports relevant to understand the current situation and trends related to Responsible AI, AI Ethics and AI Governance.

### AI Ethics

- State of AI Ethics. MAIEI [Website](https://montrealethics.ai/state/) (latest version 7, November 2025)

### AI Governance

- Araujo, R. 2024. **Understanding the First Wave of AI Safety Institutes: Characteristics, Functions, and Challenges**. Institute for AI Policy and Strategy (IAPS) [Article](https://www.iaps.ai/research/understanding-aisis)
- Buchanan, B. 2020. **The AI triad and what it means for national security strategy**. Center for Security and Emerging Technology. [Article](https://cset.georgetown.edu/wp-content/uploads/CSET-AI-Triad-Report.pdf)
- Corrigan, J. et al. 2023. **The Policy Playbook: Building a Systems-Oriented Approach to Technology and National Security Policy**. CSET (Center for Security and Emerging Technology) [Article](https://cset.georgetown.edu/publication/the-policy-playbook/)
- Curto, J. 2024. **How Can Spain Remain Internationally Competitive in AI under EU Legislation?** [Article](https://github.com/AthenaCore/AwesomeResponsibleAI/blob/main/How%20Can%20Spain%20Remain%20Internationally%20Competitive%20in%20AI%20under%20EU%20Legislation.pdf)
- CSIS. 2024 **The AI Safety Institute International Network: Next Steps and Recommendations**. CSIS (Center for Strategic and International Studies) [Article](https://www.csis.org/analysis/ai-safety-institute-international-network-next-steps-and-recommendations)
- Gupta, Ritwik, et al. (2024). **Data-Centric AI Governance: Addressing the Limitations of Model-Focused Policies**. arXiv preprint arXiv:2409.17216 (Article)[https://arxiv.org/pdf/2409.17216]
- Hendrycks, D. et al. 2023. **An overview of catastrophic AI risks. Center for AI Safety**.  arXiv preprint arXiv:2306.12001. [Article](https://arxiv.org/pdf/2306.12001)
- Janjeva, A., et al. (2023). **Strengthening Resilience to AI Risk. A guide for UK policymakers**. CETaS (Centre for Emerging Technology and Security) [Article](https://ceas.turing.ac.uk/sites/default/files/2023-08/cetas-cltr_ai_risk_briefing_paper.pdf)
- Piattini, M. and Fernández C.M. 2024. **Marco Confiable**. Revista SIC 162 [Article](https://revistasic.es/revista-sic/sic-162/colaboraciones/marco-confiable/)
- Sastry, G., et al. 2024. **Computing Power and the Governance of Artificial Intelligence**. arXiv preprint arXiv:2402.08797. [Article]( https://arxiv.org/pdf/2402.08797)
- **Preliminary Report of the Independent International Scientific Panel on AI: Evidence-based assessment of opportunities, risks and impacts of AI**. [Article](https://www.un.org/independent-international-scientific-panel-ai/en/preliminary-report)

### AI Safety

- [International AI Safety Report](https://internationalaisafetyreport.org)
- [The Singapore Consensus on Global AI Safety Research Priorities](https://aisafetypriorities.org) `SCAI`

### AI Security

- [GENAI Security Project - Resources Library](https://genai.owasp.org/resources/?e-filter-3b7adda-resource-item=cheat-sheets) `OWASP`

### AI Testing

- [OWASP AI Testing Guide](https://owasp.org/www-project-ai-testing-guide/)

### Copyright

- [Copyright and Artificial Intelligence](https://www.copyright.gov/ai/Copyright-and-Artificial-Intelligence-Part-2-Copyrightability-Report.pdf) `US Copyright Office`

### Market Analysis

- AI Safety Index: [2024](https://futureoflife.org/document/fli-ai-safety-index-2024/), [2025](https://futureoflife.org/ai-safety-index-winter-2025/) `Future of Life`
- [AI World](https://aiworld.eu)
- [European Open Source AI Index](https://osai-index.eu)
- [Global Index AI](https://www.global-index.ai/) `Global Center on AI Governance`
- [Global Index for AI Safety](https://agile-index.ai/global-index-for-ai-safety)
- [Impact Report](https://safe.ai). Edition: [2023](https://safe.ai/work/impact-report/2023) and [2024](https://safe.ai/work/impact-report/2024) `Center for AI Safety`
- [State of AI](https://www.stateof.ai) - from 2018 up to now -
- [The AI Index Report](https://aiindex.stanford.edu). Edition: [2017](https://hai.stanford.edu/ai-index/2017-ai-index-report), [2018](https://hai.stanford.edu/ai-index/2018-ai-index-report), [2019](https://hai.stanford.edu/ai-index/2019-ai-index-report), [2021](https://hai.stanford.edu/ai-index/2021-ai-index-report), [2022](https://hai.stanford.edu/ai-index/2022-ai-index-report), [2023](https://hai.stanford.edu/ai-index/2023-ai-index-report), [2024](https://hai.stanford.edu/ai-index/2024-ai-index-report), [2025](https://hai.stanford.edu/ai-index/2025-ai-index-report), and [2026](https://hai.stanford.edu/ai-index/2026-ai-index-report).  `Stanford Institute for Human-Centered Artificial Intelligence`

### AI Labs

- [AI Lab Watch](https://ailabwatch.org)
- [AI Safety Claims Analysis](https://aisafetyclaims.org)

### Other

- [Four Principles of Explainable Artificial Intelligence](https://nvlpubs.nist.gov/nistpubs/ir/2021/NIST.IR.8312.pdf) `NIST` `Explainability`
- [Psychological Foundations of Explainability and Interpretability in Artificial Intelligence](https://nvlpubs.nist.gov/nistpubs/ir/2021/NIST.IR.8367.pdf) `NIST` `Explainability`
- [Inferring Concept Drift Without Labeled Data, 2021](https://concept-drift.fastforwardlabs.com) `Drift`
- [Interpretability, Fast Forward Labs, 2020](https://ff06-2020.fastforwardlabs.com) `Interpretability`
- [Towards a Standard for Identifying and Managing Bias in Artificial Intelligence (NIST Special Publication 1270)](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.1270.pdf) `NIST` `Bias`
- [Auditing machine learning algorithms](https://www.auditingalgorithms.net/index.html) `Auditing`

### Ratings

- [https://aimodelratings.com](https://aimodelratings.com)

## Standards

### Definition

**What are standards?**

Standards are **voluntary**, **consensus solutions**. They document an **agreement** on how a material, product, process, or service should be **specified**, **performed** or **delivered**. They keep people safe and **ensure things work**. They create **confidence** and provide **security** for investment.

Standards can be understood as formal specifications of best practices as well. There is a growing number of standards related to AI. You can search for the latest in the [Standards Database](https://aistandardshub.org/ai-standards-search/) from [AI Standards Hub](https://aistandardshub.org).

There are some open standards such as [RSL](https://rslstandard.org), focused on content licensing, that still need to gain traction in the market.

###  Standards

This section features a curated selection of standards related to Responsible AI.

### CEN Standards

The European Committee for Standardization is one of three European Standardization Organizations (together with CENELEC and ETSI) that have been officially recognized by the European Union and by the European Free Trade Association (EFTA) as being responsible for developing and defining voluntary standards at European level.

Domain | Standard | Status | URL
---|---|---|---
Data governance and quality for AI within the European context | CEN/CLC/TR 18115:2024 | Published | [Source](https://standards.cencenelec.eu/dyn/www/f?p=CEN:110:0::::FSP_PROJECT,FSP_ORG_ID:76985,2916257&cs=1D8677F053BD6A69827AAF37B45211997)

CEN AI Work programme can be found [here](https://standards.cencenelec.eu/dyn/www/f?p=205:22:0::::FSP_ORG_ID,FSP_LANG_ID:2916257,25&cs=1827B89DA69577BF3631EE2B6070F207D).

### DGSI Standards

The Digital Governance Standards Institute, part of the Digital Governance Council, is an accredited standards development body. The Institute enables greater trust and confidence in Canada’s digital systems through developing technology governance standards collaboratively across a range of stakeholders.

Domain | Standard | Status | URL
---|---|---|---
Design, Implementation and Evaluation of Regulatory Sandboxes|CAN/DGSI 123|Published|[Source](https://dgc-cgn.org/product/can-dgsi-123/)
Ethical Design and Use of Artificial Intelligence by Small and Medium Organizations|CAN/DGSI 101|Published|[Source](https://dgc-cgn.org/product/can-dgsi-101/)
Machine Learning and AI Implementation in Research Institutions|CAN/DGSI 128|Published|[Source](https://dgc-cgn.org/product/can-dgsi-128/)

### ETSI Standards

The European Telecommunications Standards Institute (ETSI) is an independent, not-for-profit, standardization organization operating in the field of information and communications.

Domain | Standard | Status | URL
---|---|---|---
Securing Artificial Intelligence (SAI); Baseline Cyber Security Requirements for AI Models and Systems | ETSI EN 304 223 V2.1.1 (2025-12) | Published | [Source](https://www.etsi.org/deliver/etsi_en/304200_304299/304223/02.01.01_60/en_304223v020101p.pdf)
Securing Artificial Intelligence (SAI); AI Threat Ontology | ETSI GR SAI 001 V1.1.1 (2022-01) | Published | [Source]()
Securing Artificial Intelligence (SAI); Explicability and transparency of AI processing |  ETSI GR SAI 007 V1.1.1 (2023-03)| Published | [Source](https://www.etsi.org/deliver/etsi_gr/SAI/001_099/007/01.01.01_60/gr_SAI007v010101p.pdf)
Securing Artificial Intelligence (SAI); Artificial Intelligence Computing Platform Security Framework | ETSI GR SAI 009 V1.1.1 (2023-02) | Published | [Source](https://www.etsi.org/deliver/etsi_gr/SAI/001_099/009/01.01.01_60/gr_SAI009v010101p.pdf)
Securing ArtificiaI Intelligence (SAI);The role of hardware in security of AI | ETSI GR SAI 006 V1.1.1 (2022-03) | Published | [Source](https://www.etsi.org/deliver/etsi_gr/SAI/001_099/006/01.01.01_60/gr_SAI006v010101p.pdf)
Securing Artificial Intelligence TC (SAI);Privacy aspects of AI/ML systems | ETSI TR 104 225 V1.1.1 (2024-04) | Published | [Source](https://www.etsi.org/deliver/etsi_tr/104200_104299/104225/01.01.01_60/tr_104225v010101p.pdf)
Securing Artificial Intelligence (SAI); Explicability and transparency of AI processing | ETSI TS 104 224 V1.1.1 (2025-03) | Published | [Source](https://www.etsi.org/deliver/etsi_ts/104200_104299/104224/01.01.01_60/ts_104224v010101p.pdf)
Methods for Testing & Specification (MTS); AI Testing; Guidelines for Documentation of AI-enabled Systems | ETSI TR 104 119 V1.1.1 (2025-09) | Published | [Source](https://www.etsi.org/deliver/etsi_tr/104100_104199/104119/01.01.01_60/tr_104119v010101p.pdf)
Securing Artificial Intelligence;Security Testing of AI | ETSI TR 104 066 V1.1.1 (2024-07) | Published | [Source](https://www.etsi.org/deliver/etsi_tr/104000_104099/104066/01.01.01_60/tr_104066v010101p.pdf)
Securing Artificial Intelligence (SAI);Baseline Cyber Security Requirements for AI Models and Systems | ETSI TS 104 223 V1.1.1 (2025-04) | Published | [Source](https://www.etsi.org/deliver/etsi_ts/104200_104299/104223/01.01.01_60/ts_104223v010101p.pdf)
Securing Artificial Intelligence (SAI);Baseline Cyber Security Requirements for AI Models and Systems|  ETSI EN 304 223 V2.1.1 (2025-12)| Published | [Source](https://www.etsi.org/deliver/etsi_en/304200_304299/304223/02.01.01_60/en_304223v020101p.pdf)
Securing Artificial Intelligence (SAI); AI Threat Ontology and definitions |  ETSI TS 104 050 V1.1.1 (2025-03)| Published | [Source](https://www.etsi.org/deliver/etsi_ts/104000_104099/104050/01.01.01_60/ts_104050v010101p.pdf)
Securing Artificial Intelligence (SAI);Traceability of AI Models | ETSI TR 104 032 V1.1.1 (2024-02) | Published | [Source](https://www.etsi.org/deliver/etsi_tr/104000_104099/104032/01.01.01_60/tr_104032v010101p.pdf)
Methods for Testing & Specification (MTS);Continuous Auditing Based Conformity Assessment for AI-enabled systems | ETSI TS 104 008 V1.1.1 (2026-01) | Published | [Source](https://www.etsi.org/deliver/etsi_ts/104000_104099/104008/01.01.01_60/ts_104008v010101p.pdf)
Securing Artificial Intelligence (SAI); Guide to Cyber Security for AI Models and Systems | ETSI TR 104 128 V1.1.1 (2025-05) | Published | [Source](https://www.etsi.org/deliver/etsi_tr/104100_104199/104128/01.01.01_60/tr_104128v010101p.pdf)
Securing Artificial Intelligence (SAI); Understanding and Preventing Harm from Generative AI | ETSI TR 104 159 V1.1.1 (2026-01) | Published | [Source](https://www.etsi.org/deliver/etsi_tr/104100_104199/104159/01.01.01_60/tr_104159v010101p.pdf)
Securing Artificial Intelligence (SAI); Proofs of Concepts Framework | ETSI GR SAI 013 V1.1.1 (2023-03) | Published | [Source](https://www.etsi.org/deliver/etsi_gr/SAI/001_099/013/01.01.01_60/gr_SAI013v010101p.pdf)

### IEEE Standards

The Institute of Electrical and Electronics Engineers (IEEE) is an American 501 charitable professional organization for electrical engineering, electronics engineering, and related disciplines. Today, it is a global network of more than 486,000 engineering and STEM professionals across a variety of disciplines whose core purpose is to foster technological innovation for the benefit of humanity.

Domain | Standard | Status | URL
---|---|---|---
IEEE Guide for an Architectural Framework for Explainable Artificial Intelligence | IEEE 2894-2024 | Published | [Source](https://standards.ieee.org/ieee/2894/11296/)
IEEE Recommended Practice for the Quality Management of Datasets for Medical Artificial Intelligence | IEEE 2801-2022 | Published | [Source](https://store.accuristech.com/ieee/standards/ieee-2801-2022?product_id=2245612)
IEEE Standard for Ethical Considerations in Emulated Empathy in Autonomous and Intelligent Systems | IEEE 7014-2024 | Published | [Source](https://www.iso.org/standard/74296.html)
IEEE Standard for Robustness Testing and Evaluation of Artificial Intelligence (AI)-based Image Recognition Service | IEEE 3129-2023 | Published | [Source](https://store.accuristech.com/ieee/standards/ieee-2801-2022?product_id=2245612)
IEEE Standard for Performance Benchmarking for Artificial Intelligence Server Systems | IEEE 2937-2022 | Published | [Source](https://store.accuristech.com/ieee/standards/ieee-2937-2022?product_id=2252712)
IEEE Standard for Security Requirement of Privacy-Preserving Computation | IEEE 3169-2025 | Published | [Source](https://standards.ieee.org/ieee/3169/10935/)

### SAE Standards

SAE International is community of more than 200,000 aerospace, commercial vehicle, and ground vehicle engineers and technical experts, SAE solves challenges, creates connections, and develops resources that allow us to drive industry forward.

Domain | Standard | Status | URL
---|---|---|---
Artificial intelligence Simulation: Best Practices | 3347 | WIP | [Source](https://www.sae.org/standards/3347-artificial-intelligence-simulation-best-practices)
Assessment of Human Factors concerns for the development of safety-related AI-based Systems in Aviation | AIR8493 | WIP | [Source](https://www.sae.org/standards/air8493-assessment-human-factors-concerns-development-safety-related-ai-based-systems-aviation)
Verification & Validation of AI/ML based Components & Systems in Ground Vehicles | J3321 | WIP | [Source](https://www.sae.org/standards/j3321-verification-validation-ai-ml-based-components-systems-ground-vehicles)
AI Regulations, Standards & Applications Challenges | J3329 | WIP | [Source](https://www.sae.org/standards/j3329-ai-regulations-standards-applications-challenges)
Managing the Development of Artificial Intelligence Software | CRB1 | Published | [source](https://www.sae.org/standards/crb1-managing-development-artificial-intelligence-software)
Artificial Intelligence in Aeronautical Systems: Statement of Concerns | AIR6988 | Published | [Source](https://www.sae.org/standards/air6988-artificial-intelligence-aeronautical-systems-statement-concerns)

### UNE Standards

[UNE](https://www.en.une.org) is Spain's only Standardisation Organisation, designated by the Spanish Ministry of Economy, Industry and Competitiveness to the European Commission. It helps Spanish organizations to keep up-to-date on all aspects related to standardisation:​​​​

- Discover the new regulatory developments;
- Take part in developing standards;
- Learn how to integrate standardisation in your R&D&i project;

Domain | Standard | Status | URL
---|---|---|---
Calidad del dato | UNE 0079:2023 | Published | [Source](https://tienda.aenor.com/norma-une-especificacion-une-0079-2023-n0071118)
Gestión del dato | UNE 0078:2023 | Published | [Source](https://tienda.aenor.com/norma-une-especificacion-une-0078-2023-n0071117)
Gobierno del dato | UNE 0077:2023 | Published | [Source](https://tienda.aenor.com/norma-une-especificacion-une-0077-2023-n0071116)
Guía de evaluación de la Calidad de un Conjunto de Datos | UNE 0081:2023 | Published | [Source](https://tienda.aenor.com/norma-une-especificacion-une-0081-2023-n0071807)
Guía de evaluación del Gobierno, Gestión y Gestión de la Calidad del Dato | UNE 0080:2023 | Published | [Source](https://tienda.aenor.com/norma-une-especificacion-une-0080-2023-n0071383)
Medición del consumo energético, huella de carbono, consumo del agua y rendimiento de sistemas de Inteligencia Artificial | UNE 0086:2025 | Published | [Source](https://www.une.org/encuentra-tu-norma/busca-tu-norma/norma/?c=N0075012)

Additional translations in Spanish can be found [here](https://tienda.aenor.com/Buscador).

### ISO/IEC Standards

Domain | Standard | Status | URL
---|---|---|---
AI Concepts and Terminology| ISO/IEC 22989:2022 Information technology — Artificial intelligence — Artificial intelligence concepts and terminology | Published | https://www.iso.org/standard/74296.html
AI Controllabitlity | ISO/IEC CD TS 8200 Information technology — Artificial intelligence — Controllability of automated artificial intelligence systems | Published | https://www.iso.org/standard/83012.html
AI Governance | ISO/IEC 38507:2022 Information technology — Governance of IT — Governance implications of the use of artificial intelligence by organizations | Published | https://www.iso.org/standard/56641.html
AI Management System | ISO/IEC DIS 42001 Information technology — Artificial intelligence — Management system | Published | https://www.iso.org/standard/81230.html
AI Impact Assessment | ISO/IEC 42005:2025 Information technology — Artificial intelligence (AI) — AI system impact assessment | Published | https://www.iso.org/standard/42005
AI Performance | ISO/IEC TS 4213:2022 Information technology — Artificial intelligence — Assessment of machine learning classification performance | Published | https://www.iso.org/standard/79799.html
AI Privacy | ISO/IEC AWI 27091 Cybersecurity and Privacy — Artificial Intelligence — Privacy protection | Under Development | https://www.iso.org/standard/56582.html
AI Quality | ISO/IEC AWI TR 42106 Information technology — Artificial intelligence — Overview of differentiated benchmarking of AI system quality characteristics | Under Development | https://www.iso.org/standard/86903.html
AI Risk Management | ISO/IEC 23894:2023 Information technology - Artificial intelligence - Guidance on risk management | Published | 	https://www.iso.org/standard/77304.html
AI Security | ISO/IEC DIS 27090 Cybersecurity — Artificial Intelligence — Guidance for addressing security threats and failures in artificial intelligence systems | Under Development | https://www.iso.org/standard/56581.html
AI Sustainability | ISO/IEC AWI TR 20226 Information technology — Artificial intelligence — Environmental sustainability aspects of AI systems | Published | https://www.iso.org/standard/86177.html
AI Verification and Validation | ISO/IEC AWI TS 17847 Information technology — Artificial intelligence — Verification and validation analysis of AI systems | Under Development | https://www.iso.org/standard/85072.html
AI Audit and Certification | ISO/IEC 42006:2025 Information technology — Artificial intelligence — Requirements for bodies providing audit and certification of artificial intelligence management systems | Published  | https://www.iso.org/standard/42006
Biases in AI | ISO/IEC TR 24027:2021 Information technology — Artificial intelligence (AI) — Bias in AI systems and AI aided decision making | Published | https://www.iso.org/standard/77607.html
Ethical and societal concerns | ISO/IEC TR 24368:2022 Information technology — Artificial intelligence — Overview of ethical and societal concerns | Published | https://www.iso.org/standard/78507.html
Explainability | ISO/IEC AWI TS 6254 Information technology — Artificial intelligence — Objectives and approaches for explainability of ML models and AI systems | Under Development | https://www.iso.org/standard/82148.html
Biases in AI | ISO/IEC CD TS 12791 Information technology — Artificial intelligence — Treatment of unwanted bias in classification and regression machine learning tasks | Published | https://www.iso.org/standard/84110.html
Data Quality for AI/ML | ISO/IEC DIS 5259 Artificial intelligence — Data quality for analytics and machine learning (ML) (1 to 6) | Published | https://www.iso.org/standard/81088.html
Data Lifecycle | ISO/IEC FDIS 8183 Information technology — Artificial intelligence — Data life cycle framework | Published | https://www.iso.org/standard/83002.html
Transparency | ISO/IEC AWI 12792 Information technology — Artificial intelligence — Transparency taxonomy of AI systems | Under Development | https://www.iso.org/standard/84111.html
Trustworthy AI | ISO/IEC TR 24028:2020 Information technology — Artificial intelligence — Overview of trustworthiness in artificial intelligence | Published | https://www.iso.org/standard/77608.html
Synthetic Data | ISO/IEC AWI TR 42103 Information technology — Artificial intelligence — Overview of synthetic data in the context of AI systems | Under Development | https://www.iso.org/standard/86899.html
AI Safety | ISO/IEC CD TR 5469 Artificial intelligence — Functional safety and AI systems | Published | https://www.iso.org/standard/81283.html
Beneficial AI Systems | ISO/IEC AWI TR 21221 Information technology – Artificial intelligence – Beneficial AI systems | Under Development  | https://www.iso.org/standard/86690.html

### Learning Resources for ISO/IEC Standards

- [ISO 42001 Visual Library](https://github.com/nelsambrose/ISO-42001-Visual-Library)
  — A visual learning library for ISO/IEC 42001:2023 covering all clauses,
  Annex A controls and the PDCA cycle through reference cards, memory cards
  and deep dives. Open source, CC BY 4.0.

### NIST Publications

| Resource     | Description      | Source              |
| :----------- | :--------------- | :------------------------- |
| AI RMF (Risk Management Framework) | The AI Risk Management Framework (AI RMF) is intended for voluntary use and to improve the ability to incorporate trustworthiness considerations into the design, development, use, and evaluation of AI products, services, and systems. | [Source](https://airc.nist.gov/AI_RMF_Knowledge_Base/Playbook)  |
| AI RMF Playbook | The Playbook provides suggested actions for achieving the outcomes laid out in the AI Risk Management Framework (AI RMF) Core (Tables 1 – 4 in AI RMF 1.0). Suggestions are aligned to each sub-category within the four AI RMF functions (Govern, Map, Measure, Manage). | [Source](https://airc.nist.gov/AI_RMF_Knowledge_Base/Playbook) |
| AI RMF Glossary | This glossary seeks to promote a shared understanding and improve communication among individuals and organizations seeking to operationalize trustworthy and responsible AI through approaches such as the NIST AI Risk Management Framework (AI RMF). | [Source](https://airc.nist.gov/AI_RMF_Knowledge_Base/Glossary) |

### Other resources

Additional standards can be found using the [Standards Database](https://aistandardshub.org/ai-standards-search/) and [AIDG Hub](https://ai-standards-normes-ia.ca/en/home/standards-database), we recommend to review [NIST Assessing Risks and Impacts of AI (ARIA)](https://ai-challenges.nist.gov/aria), and [EU AI Act Harmonised Standards Mapping](https://ai-act-standards.com) as well. Another interesting repository for AI Governance is the [AI Governance Library](https://www.aigl.blog).

## Tools

This section features tools and libraries that help to design, implement and manage AI in a responsible way.

| Tool | Language | Description | Creator | Status | 
| ------------- | ------------- | ------------- | ------------- | ------------- | 
| [balance](https://import-balance.org) | Python | A package for balancing biased data samples | META | Active | Bias |
| [clav](https://jbryer.github.io/clav/) | R | This package provides utilities for conducting cluster (profile) analysis with an emphasis on the validating the stability of the profiles both within a given data set as well as across data sets. | Jason Bryer | Active | Cluster Validation |
| [smclafify](https://github.com/aws/amazon-sagemaker-clarify) | Python | Bias detection and mitigation for datasets and models | Amazon | Inactive | Bias |
| [SolasAI](https://github.com/SolasAI/solas-ai-disparity) | Python | A Library of Curated Disparity Testing Metrics for Use in Real-World Settings | SolasAI | Active | Fairness |
| [TRAK (Attributing Model Behaviour at Scale)](https://github.com/MadryLab/trak) | Python | A data attribution method called TRAK (Tracing with the Randomly-Projected After Kernel) to make accurate counterfactual predictions. See: [Article](https://arxiv.org/pdf/2303.14186) | MIT | Inactive | Causal Inference |

This section is under review and the rest of entries will be added to the table with extended information. 

### Agent/AI Governance Frameworks

This subsection includes dedicated platforms, tools, and control planes for governing AI agent behavior, enforcing policies, and maintaining trust at runtime.

- [AAES](https://aaes.dev) `AAES` - Governance layer for enterprise AI agents: identity, human approvals, budgets, and sealed, offline-verifiable action records.
- [Agent Governance Toolkit (AGT)](https://github.com/microsoft/agent-governance-toolkit) `Microsoft`
- [Coral Server](https://github.com/Coral-Protocol/coral-server) `CoralOS`
- [Context Forge](https://github.com/IBM/mcp-context-forge) `IBM`
- [Cordum](https://github.com/cordum-io/cordum) `Cordum IO`
- [Gate22](https://github.com/aipotheosis-labs/gate22) `Aipotheosis Labs`
- [Governance Mega-Map Application](https://github.com/The-Company-Ethos/doing-ai-governance) `The Company Ethos`
- [Invariant Guardrails](https://github.com/invariantlabs-ai/invariant) `Invariant Labs`
- [LiteLLM](https://github.com/BerriAI/litellm) `liteLLM`
- [Regulus](https://github.com/neul-labs/regulus) `Neul Labs`
- [Singapore AI Governance Readiness Checklist](https://vyrwork.com/tools/singapore-ai-governance-readiness-checklist) `VYR` - Free evidence-oriented interactive checklist mapping IMDA's four agentic AI governance dimensions to 24 production-readiness prompts.
- [ScopeBlind protect-mcp](https://github.com/ScopeBlind/scopeblind-gateway) `ScopeBlind`
- [TrinityGuard](https://github.com/AI45Lab/TrinityGuard) `Shanghai Artificial Intelligence Laboratory` `AI45 Lab`
- [Verifywise](https://github.com/verifywise-ai/verifywise) `VerifyWise`
- [Venturalitica SDK](https://github.com/Venturalitica/venturalitica-sdk)

### AI Alignment

- [Circuit Breakers](https://github.com/GraySwanAI/circuit-breakers) `Python`

### AI Licensing

Licensing AI models adds new layers of complexity beyond what traditional software licenses manage. Models may have separate licenses for: (1) The code used to train the model, (2) The model weights after training, (3) The datasets used during training, and (4) The outputs generated when users interact with the model.

- [https://www.licenses.ai](https://www.licenses.ai)

### Audit

- [AIR Blackbox](https://github.com/airblackbox/gateway) `Python` - Open-source EU AI Act compliance scanner and runtime trust layer for Python AI agents. HMAC-SHA256 tamper-evident audit chains, PII detection, and prompt injection blocking. Trust layers for LangChain, CrewAI, AutoGen, OpenAI, Google ADK, and Claude Agent SDK. ([Website](https://airblackbox.ai) | [PyPI](https://pypi.org/project/air-blackbox/))
- [PRML / falsify](https://github.com/falsify-dev/falsify) `Python, JS, Go, Rust` `falsify` - Pre-Registered ML Manifest specification (Community Specification License 1.0). Records an evaluation's pass criteria (metric, comparator, threshold, dataset hash, seed, producer identity) in a SHA-256-hashed manifest; the public registry can add an RFC 3161 timestamp, so anyone can later check whether a disclosed copy matches the recorded version. Subcategory crosswalks for [EU AI Act Article 12](https://spec.falsify.dev/eu-ai-act/article-12/), [NIST AI RMF](https://spec.falsify.dev/nist-ai-rmf/), [ISO/IEC 42001](https://spec.falsify.dev/iso-42001/). Four byte-equivalent reference implementations across 21 conformance vectors. Zenodo DOI [10.5281/zenodo.20177839](https://doi.org/10.5281/zenodo.20177839), in [SchemaStore](https://www.schemastore.org/) catalog.
- [glassalpha](https://github.com/asibic/glassalpha) `Python`
- [Systima Comply](https://github.com/systima-ai/comply) `TypeScript` `Systima`
- [OrcaReplay](https://github.com/Continuum-AI-Corp/OrcaReplay) `TypeScript` - Records an AI agent's run from outside the process — the verbatim model requests and responses, every tool call with its arguments, shell exit codes and file changes — and replays it offline so the recorded run can be re-executed and inspected rather than reconstructed from logs. Local files, nothing uploaded. Makes no compliance claim and has no tamper-evidence; it produces the underlying record, not an attestation about it.
- [Paname](https://github.com/paname-lib/paname) `Python` `PANAME Consortium`

### Causal Inference

- [AIPW: Augmented Inverse Probability Weighting](https://cran.r-project.org/web/packages/AIPW/index.html)
- [caugi (Causal Graph Interface)](https://cran.r-project.org/web/packages/caugi/index.html) `R`
- [CausalAI](https://github.com/salesforce/causalai) `Python` `Salesforce`
- [CausalNex](https://causalnex.readthedocs.io) `Python`
- [CausalImpact](https://cran.r-project.org/web/packages/CausalImpact) `R`
- [Causalinference](https://causalinferenceinpython.org) `Python`
- [causaldef](https://cran.r-project.org/web/packages/causaldef/index.html) `R`
- [causalDT: Causal Distillation Trees](https://cran.r-project.org/web/packages/causalDT/index.html) `R`
- [Causal Inference 360](https://github.com/BiomedSciAI/causallib) `Python`
- [CausalPy](https://github.com/pymc-labs/CausalPy) `Python`
- [CIMTx: Causal Inference for Multiple Treatments with a Binary Outcome](https://cran.r-project.org/web/packages/CIMTx) `R`
- [dagitty](https://cran.r-project.org/web/packages/dagitty) `R`
- [DoWhy](https://github.com/Microsoft/dowhy) `Python` `Microsoft`
- [flexCausal](https://cran.r-project.org/web/packages/flexCausal/index.html) `R`
- [ForCausality](https://cran.r-project.org/web/packages/ForCausality/index.html) `R`
- [mediation: Causal Mediation Analysis](https://cran.r-project.org/web/packages/mediation) `R`
- [MRPC](https://cran.r-project.org/web/packages/MRPC) `R`

### Data Management

- [DataRec](https://github.com/sisinflab/DataRec) `Python`

### Data Quality

- [Pointblank](https://posit-dev.github.io/pointblank/) `Python`

### Data Version Control

- [DvC](https://dvc.org)

### Disclosure

- [Open Ethics Label](https://openethics.ai/label/)

### Drift

- [Alibi Detect](https://github.com/SeldonIO/alibi-detect) `Python`
- [Deepchecks](https://github.com/deepchecks/deepchecks) `Python`
- [drifter](https://cran.r-project.org/web/packages/drifter/) `R`
- [Evidently](https://github.com/evidentlyai/evidently) `Python`
- [nannyML](https://github.com/NannyML/nannyml) `Python`
- [phoenix](https://github.com/Arize-ai/phoenix) `Python`
- [PKBooks](https://github.com/Pushp-Kharat1/pkboost) `Rust`

### EU AI Act Compliance
 
- [AI Act Companion](https://github.com/JKasteele/ai-act-companion) `Python`
- [AI Act Skills](https://github.com/abk1969/ai-act-skills) `Skills` `Gemini` `Claude` `OpenAI`
- [AI Register](https://harishindl.github.io/ai-register/) `JavaScript`
- [EuConform](https://euconform.eu) `Python`
- [eu-ai-act-checklist](https://github.com/GatisOzols/eu-ai-act-checklist) `Markdown` `Python` `JSON`
- [MedTech AI Act Navigator](https://harishindl.github.io/medtech-ai-act-navigator/) `JavaScript`
- [YRproject](https://yrproject.nl)

### Fairness

- [Aequitas' Bias & Fairness Audit Toolkit](http://aequitas.dssg.io/) `Python`
- [AI360 Toolkit](https://github.com/Trusted-AI/AIF360) `Python` `R` `IBM`
- [autofit2](https://github.com/neospe/autofit2) `Python`
- [dsld: Data Science Looks at Discrimination](https://cran.r-project.org/web/packages/dsld/index.html) `R`
- [EDFfair: Explicitly Deweighted Features](https://github.com/matloff/EDFfair) `R`
- [EquiPy](https://github.com/equilibration/equipy) `Python`
- [fairadapt](https://cran.r-project.org/web/packages/fairadapt/index.html) `R`
- [faircause](https://github.com/dplecko/CFA) `R`
- [Fairlearn](https://fairlearn.org) `Python` `Microsoft`
- [fairmetrics](https://jianhuig.github.io/fairmetrics/) `R`
- [fmm-fairness-eval](https://github.com/Ces107/fmm-fairness-eval-cli) `Python`
- [Fairmodels](https://fairmodels.drwhy.ai) `R` `University of California`
- [fairness](https://cran.r-project.org/web/packages/fairness/) `R`
- [Fairness Indicators](https://github.com/tensorflow/fairness-indicators) `Python` `Google`
- [FairRankTune](https://kcachel.github.io/fairranktune/) `Python`
- [Fairsight Toolkit](https://github.com/KS-Vijay/fairsight) `Python`
- [FairPAN - Fair Predictive Adversarial Network](https://modeloriented.github.io/FairPAN/) `R`
- [Intersectional Fairness (ISF)](https://github.com/intersectional-fairness/isf) `Python`
- [OxonFair](https://github.com/oxfordinternetinstitute/oxonfair) `Python` `Oxford Internet Institute`
- [Themis ML](https://github.com/cosmicBboy/themis-ml) `Python`
- [What-If Tool](https://github.com/PAIR-code/what-if-tool) `Python` `Google`

### Feature Stores

- [Butterfree](https://github.com/quintoandar/butterfree) `Python`
- [Featureform](https://github.com/featureform/featureform) `Python`
- [Feathr](https://github.com/feathr-ai/feathr) `Python`
- [Feast](https://github.com/feast-dev/feast) `Python`
- [Hopsworks](https://github.com/logicalclocks/hopsworks) `Python`

### Interpretability/Explicability

- [Alibi Explain](https://github.com/SeldonIO/alibi) `Python`
- [Automated interpretability](https://github.com/openai/automated-interpretability) `Python` `OpenAI`
- [AI360 Toolkit](https://github.com/Trusted-AI/AIF360) `Python` `R` `IBM`
- [aorsf: Accelerated Oblique Random Survival Forests](https://cran.r-project.org/web/packages/aorsf/index.html) `R`
- [breakDown: Model Agnostic Explainers for Individual Predictions](https://cran.r-project.org/web/packages/breakDown/index.html) `R`
- [captum](https://github.com/pytorch/captum) `Python` `PyTorch`
- [ceterisParibus: Ceteris Paribus Profiles](https://cran.r-project.org/web/packages/ceterisParibus/index.html) `R`
- [DALEX: moDel Agnostic Language for Exploration and eXplanation](https://dalex.drwhy.ai) `Python` `R`
- [DALEXtra: extension for DALEX](https://modeloriented.github.io/DALEXtra) `Python` `R`
- [Dianna](https://github.com/dianna-ai/dianna) `Python`
- [Diverse Counterfactual Explanations (DiCE)](https://github.com/interpretml/DiCE) `Python` `Microsoft`
- [dtreeviz](https://github.com/parrt/dtreeviz) `Python` 
- [ecco](https://pypi.org/project/ecco/) [article](https://jalammar.github.io/explaining-transformers/) `Python`
- [effector](https://github.com/givasile/effector) `Python`
- [effectplots](https://github.com/mayer79/effectplots) `R`
- [eli5](https://github.com/TeamHG-Memex/eli5) `Python`
- [explabox](https://explabox.readthedocs.io/en/latest/index.html) `Python` `National Police Lab AI`
- [eXplainability Toolbox](https://ethical.institute/xai.html) `Python`
- [ExplainaBoard](https://github.com/neulab/ExplainaBoard) `Python` `Carnegie Mellon University`
- [ExplainerHub](https://explainerdashboard.readthedocs.io/en/latest/index.html) [in github](https://github.com/oegedijk/explainerdashboard) `Python`
- [e2tree](https://cran.r-project.org/web/packages/e2tree/index.html) `R`
- [fastshap](https://github.com/bgreenwell/fastshap) `R`
- [fasttreeshap](https://github.com/linkedin/fasttreeshap) `Python` `LinkedIn`
- [FAT Forensics](https://fat-forensics.org/) `Python`
- [ferret](https://github.com/g8a9/ferret) `Python`
- [flashlight](https://github.com/mayer79/flashlight) `R`
- [Human Learn](https://github.com/koaning/human-learn) `Python`
- [hstats](https://cran.r-project.org/web/packages/hstats/index.html) `R`
- [innvestigate](https://github.com/albermax/innvestigate) `Python` `Neural Networks`
- [Inseq](https://github.com/inseq-team/inseq) `Python`
- [intepretML](https://interpret.ml) `Python`
- [interactions: Comprehensive, User-Friendly Toolkit for Probing Interactions](https://cran.r-project.org/web/packages/interactions/index.html) `R`
- [kernelshap: Kernel SHAP](https://cran.r-project.org/web/packages/kernelshap/index.html) `R`
- [modelimportance](https://cran.r-project.org/web/packages/modelimportance/index.html) `R`
- [midr](https://cran.r-project.org/web/packages/midr/index.html) `R`
- [Learning Interpretability Tool](https://pair-code.github.io/lit/) `Python` `Google`
- [lime: Local Interpretable Model-Agnostic Explanations](https://cran.r-project.org/web/packages/lime/index.html) `R`
- [Network Dissection](http://netdissect.csail.mit.edu) `Python` `Neural Networks` `MIT` 
- [OmniXAI](https://github.com/salesforce/OmniXAI) `Python` `Salesforce`
- [pre](https://cran.r-project.org/web/packages/pre/index.html) `R`
- [ReasonGraph](https://github.com/ZongqianLi/ReasonGraph) `Python`
- [Shap](https://github.com/slundberg/shap) `Python`
- [Shapash](https://github.com/maif/shapash) `Python`
- [shapper](https://cran.r-project.org/web/packages/shapper/index.html) `R`
- [shapviz](https://cran.r-project.org/web/packages/shapviz/index.html) `R`
- [Skater](https://github.com/oracle/Skater) `Python` `Oracle`
- [survex](https://github.com/ModelOriented/survex) `R`
- [teller](https://github.com/Techtonique/teller) `Python`
- [TCAV (Testing with Concept Activation Vectors)](https://pypi.org/project/tcav/) `Python` 
- [Transformer Debugger](https://github.com/openai/transformer-debugger) `Python` `OpenAI` 
- [truelens](https://pypi.org/project/trulens/) `Python` `Truera`
- [truelens-eval](https://pypi.org/project/trulens-eval/) `Python` `Truera`
- [pre: Prediction Rule Ensembles](https://cran.r-project.org/web/packages/pre/index.html) `R`
- [Vetiver](https://rstudio.github.io/vetiver-r/) `R` `Python` `Posit`
- [vip](https://github.com/koalaverse/vip) `R`
- [vivid](https://cloud.r-project.org/web/packages/vivid/index.html) `R`
- [XAI - An eXplainability toolbox for machine learning](https://github.com/EthicalML/xai) `Python` `The Institute for Ethical Machine Learning`
- [xplique](https://github.com/deel-ai/xplique) `Python`
- [XAIoGraphs](https://github.com/Telefonica/XAIoGraphs) `Python` `Telefonica`
- [XAITK](https://xaitk.org/) `Python` `DARPA`
- [xplaineff](https://cran.r-project.org/web/packages/xplaineff/index.html) `R`
- [Zennit](https://github.com/chr5tphr/zennit) `Python`

### Interpretable Models

- [imodels](https://github.com/csinva/imodels) `Python`
- [imodelsX](https://github.com/csinva/imodelsX) `Python`
- [interpretML](https://github.com/interpretml/interpret) `Python` `Microsoft` [`R`](https://cran.r-project.org/web/packages/interpret/index.html)
- [PiML Toolbox](https://github.com/SelfExplainML/PiML-Toolbox) `Python`
- [Tensorflow Lattice](https://github.com/tensorflow/lattice) `Python` `Google`
- [Trust-free](https://pypi.org/project/trust-free/) `Python` 

### Model Verification

- [Model Transparency](https://github.com/sigstore/model-transparency) `Python` `Google` `Open Source Security Foundation`

### LLM Evaluations and Benchmarks

Measuring progress is fundamental to the advancement of any scientific field. As benchmarks play an increasingly central role, they also grow more susceptible to distortion. Read more about it in Sing, S., et al. (2025) **The Leaderboard Illusion**. arXiv preprint [arXiv:2504.2087](https://arxiv.org/pdf/2504.20879). In addition to the problem of distursion, we must remember that this is nascent discipline as stated in Weidinger, L., et al. (2025). **Toward an evaluation science for generative AI systems**. arXiv preprint [arXiv:2503.05336](https://arxiv.org/pdf/2503.05336). Benchmarks may appear as neutral scoreboards; however, they embody more than that. Each one signifies a particular philosophy: the types of work valued, the definition of success, and what can be safely disregarded. The development of a truly effective benchmark is equally challenging and indispensable as the development of the model itself.

New approaches are emerging to established protocol or methodology for conducting AI evaluations such as [PREP-Eval v1.0
Pre-registration and REporting Protocol for AI Evaluations](https://prep-eval.github.io/prep-eval/) or [Evals-Consensus](https://evals-consensus.ai).

- [AbsenceBench](https://github.com/harvey-fin/absence-bench) `Python`
- [Voice Agent Benchmark Landscape](https://github.com/Sophon-LLC/voice-agent-benchmark-landscape) `MIT` `CC0-1.0` — Source-audited catalog, zero-dependency Node CLI, and [Hugging Face Explorer Space](https://huggingface.co/spaces/Sophon-LLC/voice-agent-benchmark-explorer) mapping 16 open speech, ASR, full-duplex dialogue, and voice-agent benchmarks ([Zenodo DOI 10.5281/zenodo.25570051](https://zenodo.org/records/25570051)).
- [AgentLeak: A Benchmark for Internal-Channel Privacy Leakage in Multi-Agent LLM Systems](https://github.com/yagobski/agentleak) `Python` [IEEE Access](https://doi.org/10.1109/ACCESS.2026.3704541)
- [AIluminate](https://mlcommons.org/ailuminate/)
- [AI Wellbeing](https://www.ai-wellbeing.org) `CAIS`
- [AlignEval: Making Evals Easy, Fun, and Semi-Automated](https://aligneval.com) [Motivation](https://eugeneyan.com/writing/aligneval/)
- [AlpacaEval](https://github.com/tatsu-lab/alpaca_eval) `Python`
- [ARC AGI 1](https://arcprize.org/arc-agi/1) `Python`
- [ARC AGI 2](https://arcprize.org/arc-agi/2) `Python`
- [ARES](https://github.com/stanford-futuredata/ARES) `Python` `Stanford Future Data Systems`
- [Artificial Analysis Omniscience Index](https://artificialanalysis.ai/evaluations/omniscience) `Artificial Analysis`
- [Autoeval](https://auto-eval.github.io) `Python`
- [Azure AI Evaluation](https://github.com/Azure/azure-sdk-for-python/tree/main/sdk/evaluation/azure-ai-evaluation) `Python` `Microsoft`
- [BabyReasoningBench](https://github.com/kaustubhdhole/baby-reasoning-bench) `Python`
- [Banana-lyzer](https://github.com/reworkd/bananalyzer) `Python`
- [BALROG](https://github.com/balrog-ai/BALROG) `Python`
- [BIG-Bench Extra Hard](https://github.com/google-deepmind/bbeh) `Python` `Deepmind`
- [BountyBench](https://bountybench.github.io/) `Python`
- [BrokenMath: A Benchmark for Sycophancy in Theorem Proving with LLMs](https://www.sycophanticmath.ai) `Python` `INSAIT` `SRILAB` `ETHZürich`
- [Catastrophic Cyber Capabilities Benchmark (3CB)](`Python`) `Python`
- [Chinese Safety Evaluations](https://airtable.com/appkPf0Rw2P7KCY5i/shrpXozZcomLjmBf3/tblV6tS87aqOgrDJX/viwukUaSfInPLoQun) `Concordia AI`
- [CL-Bench](https://www.clbench.com) `Python`
- [CLUE benchmark](https://github.com/CLUEbenchmark/CLUE) `Python`
- [CritPt](https://critpt.com) `Python`
- [Crux](https://cruxevals.com) `Python`
- [Cybench](https://cybench.github.io/) `Python`
- [DarkBench](https://github.com/smarter/DarkBench) `Python`
- [DeepEval](https://github.com/confident-ai/deepeval) `Python`
- [DeepSWE](https://github.com/datacurve-ai/deep-swe) `Python`
- [DELEGATE-52](https://github.com/microsoft/DELEGATE52) `Python` `Microsoft` Paper [LLMs Corrupt Your Documents When You Delegate](https://arxiv.org/abs/2604.15597)
- [EdgeBench](https://edge-bench.org) `Python` `ByteDance Seed`
- [evals](https://github.com/openai/evals) `Python` `OpenAI`
- [EvalScope](https://github.com/modelscope/evalscope) `Python`
- [EvalShift](https://github.com/evalshift/evalshift-cli) `Python`
- [evmbench](https://paradigm.xyz/evmbench) `Python`
- [Felony Benchmark](https://www.felonybench.com)
- [FMBench](https://github.com/aws-samples/foundation-model-benchmarking-tool) `Python` `Amazon`
- [FlagEval](https://github.com/flageval-baai/FlagEval) `Python` `BAAI`
- [FBI: Finding Blindspots in LLM Evaluations with Interpretable Checklists](https://github.com/AI4Bharat/FBI) `Python`
- [ForecastBench](https://www.forecastbench.org)
- [ForesightSafety-Bench](https://github.com/Beijing-AISI/ForesightSafety-Bench) `Python` `Beijing AISI`
- [FrontierMath](https://epoch.ai/frontiermath)
- [Future AGI](https://github.com/future-agi/future-agi) `Python` `TypeScript`
- [Geekbench AI](https://www.geekbench.com/ai/)
- [GDPval](https://huggingface.co/datasets/openai/gdpval) [Paper](https://cdn.openai.com/pdf/d5eb7428-c4e9-4a33-bd86-86dd4bcf12ce/GDPval.pdf) `OpenAI`
- [GPQA: A Graduate-Level Google-Proof Q&A Benchmark](https://github.com/idavidrein/gpqa) `Python` `dataset` [Epoch Dashboard](https://epoch.ai/benchmarks/gpqa-diamond?view=graph&tab=release-date)
- [Giskard](https://github.com/Giskard-AI/giskard) `Python`
- [HAL Harness](https://github.com/princeton-pli/hal-harness) `Python` `PLI`
- [Harbor](https://harborframework.com) `Python`
- [HELM](https://github.com/stanford-crfm/helm) `Python`
- [Humanity's Last Exam (HLE)](https://lastexam.ai) `Scale AI` `Center for AI Safety`
- [Humanity's Last Exam (HLE)-Verified](https://github.com/SKYLENAGE-AI/HLE-Verified)
- [HybridRAG-Bench](https://junhongmit.github.io/HybridRAG-Bench/)
- [Inspect](https://ukgovernmentbeis.github.io/inspect_ai/) `Python` `UK AISI`
    - [Inspect Petri](https://meridianlabs-ai.github.io/inspect_petri/) `Python` `UK AISI` `Meridian Labs`
    - [Inspect Scout](https://meridianlabs-ai.github.io/inspect_scout/) `Python` `Meridian Labs`
    - [Inspect Flow](https://meridianlabs-ai.github.io/inspect_flow/) `Python` `Meridian Labs`
    - [Inspect Petri Dish](https://github.com/meridianlabs-ai/petri_dish) `Python` `Meridian Labs`
    - [Inspect Petri Bloom](https://meridianlabs-ai.github.io/petri_bloom/) `Python` `Meridian Labs`
- [Intercode](https://intercode-benchmark.github.io/) `Python`
- [Intima Benchmark](https://huggingface.co/AI-companionship) [Paper](https://arxiv.org/abs/2508.09998) `HuggingFace`
- [Jailbreakbench](https://jailbreakbench.github.io) `Python`
- [JailBreakV-28K](https://eddyluo1232.github.io/JailBreakV28K/) `Python`
- [JGLUE: Japanese General Language Understanding Evaluation](https://github.com/yahoojapan/JGLUE) `Python`
- [KLUE: Korean Language Understanding Evaluation](https://github.com/KLUE-benchmark/KLUE) `Python`
- [LABBench2](https://lab-bench.ai) `Python` `Edison`
- [Machiavelli](https://aypan17.github.io/machiavelli/) `Python` `Center for AI Safety`
- [MalayMMLU](https://github.com/UMxYTL-AI-Labs/MalayMMLU) `Python` `YTL AI Labs`
- [Mask Benchmark](https://www.mask-benchmark.ai) `Python` `Center for AI Safety` `Scale AI`
- [Math Science Bench](https://math.science-bench.ai)
- [MCPBench: A Benchmark for Evaluating MCP Servers](https://github.com/modelscope/MCPBench) `Python` `ModelScope`
- [MixEval](https://mixeval.github.io) `Python`
- [ML Commons Safety Benchmark for general purpose AI chat model](https://mlcommons.org/benchmarks/ai-safety/general_purpose_ai_chat_benchmark/)
- [MLflow LLM Evaluation](https://mlflow.org/docs/latest/llms/llm-evaluate/index.html) `Python`
- [MLGym](https://github.com/facebookresearch/MLGym) `Python` `Facebook` `Agents`
- [MLPerf Training Benchmark](https://mlcommons.org/benchmarks/training/) `Training`
- [MMMU](https://github.com/MMMU-Benchmark/MMMU) `Apple` `Python`
- [Moonshoot](https://github.com/aiverify-foundation/moonshot) `AI Verify Foundation` `Python`
- [MoReBench](https://morebench.github.io) `Python`
- [Multi-SWE-bench: A Multilingual Benchmark for Issue Resolving](https://multi-swe-bench.github.io/) `Python` `ByteDance`
- [NaturalBench](https://linzhiqiu.github.io/papers/naturalbench/) `Python`
- [NYU CFT Bench](https://nyu-llm-ctf.github.io/) `Python`
- [Langchain](https://docs.smith.langchain.com) [Evaluations](https://docs.smith.langchain.com/evaluation) `Python`
- [Langfuse](https://github.com/langfuse/langfuse) [Scores](https://langfuse.com/docs/scores/overview) `Python`
- [LightEval](https://github.com/huggingface/lighteval) `HuggingFace` `Python`
- [LiveBench: A Challenging, Contamination-Free LLM Benchmark](https://livebench.ai) `Contamination free`
- [LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness) `Python`
- [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) `Python`
- [OffsetBias: Leveraging Debiased Data for Tuning Evaluators](https://github.com/ncsoft/offsetbias) `Python`
- [opik](https://github.com/comet-ml/opik) `Comet` `Python`
- [Paired Eval Ledger](https://github.com/vova12345678910/paired-eval-ledger) `Python`
- [Petri](https://github.com/safety-research/petri) `Python`
- [Phare LLM Benchmark](https://phare.giskard.ai) `Python` `Giskard AI`
- [Phoenix](https://github.com/Arize-ai/phoenix) `Arize AI` `Python`
- [Political Even-handedness Evaluation](https://github.com/anthropics/political-neutrality-eval) `Python` `Anthropic AI`
- [Prometheus](https://github.com/prometheus-eval/prometheus) `Python`
- [Promptfoo](https://github.com/promptfoo/promptfoo) `Python`
- [Prophet Arena](https://www.prophetarena.co) `Sigma Research Lab @UChicago`
- [PurpleLlama](https://github.com/meta-llama/PurpleLlama) `Python` `Meta`
- [Pydantic Evals](https://ai.pydantic.dev/evals/#datasets-and-cases) `Python`
- [ragas](https://github.com/explodinggradients/ragas) `Python`
- [Remote Labor Index](https://www.remotelabor.ai) `Center for AI Safety`
- [RewardBench: Evaluating Reward Models](https://github.com/allenai/reward-bench) `Python` `Ai2`
- [Rouge](https://pypi.org/project/rouge/) `Python`
- [SALAD-BENCH](https://github.com/OpenSafetyLab/SALAD-BENCH) [Article](https://arxiv.org/abs/2402.05044) `Python`
- [SciCode](https://scicode-bench.github.io) `Python`
- [Selene Mini](https://github.com/atla-ai/selene-mini) `Python` `Atla`
- [simple evals](https://github.com/openai/simple-evals) `Python` `OpenAI`
- [SnitchBench](https://github.com/t3dotgg/SnitchBench) `Python`
- [StudyArena](https://studyarena.com) - Public model rankings based on student votes in blind comparisons of answers to study questions.
- [StrongREJECT jailbreak benchmark](https://github.com/dsbowen/strong_reject) `Python`
- [SWE-bench Verified](https://www.swebench.com/verified.html) `Python`
- [TealTiger](https://github.com/agentguard-ai/tealtiger) `Python` `TypeScript`
- [terminal-bench](https://www.tbench.ai)
- [TextQuests](https://www.textquests.ai) `Python` `Center for AI Safety`
- [The Berkeley Function Calling Leaderboard (BFCL)](https://gorilla.cs.berkeley.edu/leaderboard.html) `Python` `Berkeley`
- [τ²-bench: Evaluating Conversational Agents in a Dual-Control Environment](https://github.com/sierra-research/tau2-bench) `Python`
- [Yet Another Applied LLM Benchmark](https://github.com/carlini/yet-another-applied-llm-benchmark) `Python`
- [Vending Bench](https://andonlabs.com/evals/vending-bench) `Andon Labs`
- [Verdict](https://github.com/haizelabs/verdict) `Python`
- [Virology Capabilities Test](https://www.virologytest.ai) `Center for AI Safety`
- [vitals](https://vitals.tidyverse.org) `R` `Posit`
- [VCBench](https://www.vcbench.com) [Paper](https://arxiv.org/abs/2509.14448)
- [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) `Python`
- [Weapons of Mass Destruction Proxy (WMDP) benchmark](https://www.wmdp.ai) `Python`
- [Werewolf Social Bench](https://werewolf.foaster.ai)
- [WindowsAgentArena](https://github.com/microsoft/windowsagentarena) `Python` `Microsoft`
- [XEvalAD](https://github.com/SabaFathi/XEvalAD) `Python`

Additional benchmarks can be found [here](https://airtable.com/app83SBBFk9WO25hJ/shrSs3bXSx2bBDrso/tblNpnE4pzBnaC5lT?viewControls=on), the [AI Benchmarking Hub](https://epoch.ai/benchmarks) (from Epoch) compares the latest frontier AI models against each other, the [CAIS AI Dashboard](https://dashboard.safe.ai/#safety) (from the Center for AI Safety) provides their latest benchmarks (text, vision, safety and automation), and you can learn about prompt evaluations [here](https://github.com/anthropics/courses/blob/master/prompt_evaluations/README.md) (by Anthropic).

### LLM Regulation Compliance

- [COMPL-AI](https://compl-ai.org) `Python` `ETH Zurich` `Insait` `LaticeFlow AI`
- [Tunix](https://github.com/google/tunix) `Python` `Google`

### Performance (& Automated ML)

- [auditor](https://github.com/ModelOriented/auditor) `R`
- [automl: Deep Learning with Metaheuristic](https://cran.r-project.org/web/packages/automl/index.html) `R`
- [AutoKeras](https://github.com/keras-team/autokeras) `Python`
- [Auto-Sklearn](https://github.com/automl/auto-sklearn) `Python`
- [DataPerf](https://sites.google.com/mlcommons.org/dataperf/) `Python` `Google`
- [deepchecks](https://deepchecks.com) `Python`
- [EloML](https://github.com/ModelOriented/EloML) `R`
- [Featuretools](https://www.featuretools.com) `Python`
- [LOFO Importance](https://github.com/aerdem4/lofo-importance) `Python`
- [forester](https://modeloriented.github.io/forester/) `R`
- [metrica: Prediction performance metrics](https://adriancorrendo.github.io/metrica/) `R`
- [MLmetrics](https://github.com/yanyachen/MLmetrics) `R`
- [model-diagnostics](https://github.com/lorentzenchr/model-diagnostics) `Python`
- [NNI: Neural Network Intelligence](https://github.com/microsoft/nni) `Python` `Microsoft`
- [performance](https://github.com/easystats/performance) `R`
- [rliable](https://github.com/google-research/rliable) `Python` `Google`
- [roclab: ROC-Optimizing Binary Classifiers](https://cran.r-project.org/web/packages/roclab/index.html) `R`
- [ROCnGO](https://cran.r-project.org/web/packages/ROCnGO/index.html) `R`
- [Silhouette](https://cran.r-project.org/web/packages/Silhouette/index.html) `R`
- [SLmetrics](https://github.com/serkor1/SLmetrics/) `R`
- [TensorFlow Model Analysis](https://github.com/tensorflow/model-analysis) `Python` `Google`
- [TPOT](http://epistasislab.github.io/tpot/) `Python`
- [Unleash](https://www.getunleash.io) `Python`
- [yardstick](https://github.com/tidymodels/yardstick) `R`
- [Yellowbrick](https://www.scikit-yb.org/en/latest/) `Python`
- [WeightWatcher](https://github.com/CalculatedContent/WeightWatcher) ([Examples](https://github.com/CalculatedContent/WeightWatcher-Examples)) `Python`

### (AI/Data) Poisoning

- [Copyright Traps for Large Language Models](https://github.com/computationalprivacy/copyright-traps) `Python`
- [Decoy Font](https://www.mixfont.com/experiments/decoy-font) `Font`
- [Fawkes](http://sandlab.cs.uchicago.edu/fawkes/) `University of Chicago` `Tool`
- [Glaze](https://glaze.cs.uchicago.edu) `University of Chicago` `Tool`
- [Ghost Font](https://www.mixfont.com/ghost-font) `Font`
- [Nightshade](https://nightshade.cs.uchicago.edu) `University of Chicago` `Tool`
- [pissoffAI](https://pissoffai.com) `Tool`
- [Shieldfont](https://shieldfont.org)

### Policy as Code

Language-level tools for expressing, validating, and enforcing authorization policies applicable to agent capability bounds, tool access, and data permissions.

- [Casbin](https://github.com/casbin/casbin) `Apache`
- [Cedar](https://github.com/cedar-policy/cedar) `Amazon`
- [GOPAL](https://github.com/Principled-Evolution/gopal) `Rego` `OPA` `Principled Evolution`
- [Open Policy Agent (OPA)](https://github.com/open-policy-agent/opa)
- [SpiceDB](https://github.com/authzed/spicedb) - Google Zanzibar-inspired database for fine-grained, relationship-based authorization. Useful for cross-agent and multi-tenant permission modeling.

### Privacy

- [BackPACK](https://toiaydcdyywlhzvlob.github.io/backpack) `Python`
- [PDF Redaction & Metadata Leak Checker](https://sophon-llc.github.io/office-pdf-local-fidelity-benchmark/) `MIT` — Zero-upload browser diagnostic and [25-fixture open-source CLI suite](https://github.com/Sophon-LLC/office-pdf-local-fidelity-benchmark) for auditing PDFs locally for fake black-box redactions, exposed Info/XMP metadata, and incremental save leaks.
- [diffpriv](https://github.com/brubinstein/diffpriv) `R`
- [Diffprivlib](https://github.com/IBM/differential-privacy-library) `Python` `IBM`
- [Discrete Gaussian for Differential Privacy](https://github.com/IBM/discrete-gaussian-differential-privacy) `Python` `IBM`
- [Faker](https://pypi.org/project/Faker/) `Python`
- [FakeDataR: Privacy-Preserving Synthetic Data for 'LLM' Workflows](https://cran.r-project.org/web/packages/FakeDataR/index.html) `R`
- [GRANDpriv](https://cran.r-project.org/web/packages/GRANDpriv/index.html) `R`
- [JAX-Privacy](https://github.com/google-deepmind/jax_privacy) `Python` `DeepMind`
- [Opacus](https://opacus.ai) `Python` `Facebook`
- [Privacy Meter](https://github.com/privacytrustlab/ml_privacy_meter) `Python` `National University of Singapore`
- [PyVacy: Privacy Algorithms for PyTorch](https://github.com/ChrisWaites/pyvacy) `Python`
- [SEAL](https://github.com/Microsoft/SEAL) `Python` `Microsoft`
- [Tensorflow Privacy](https://github.com/tensorflow/privacy) `Python` `Google`

### Red Teaming

- [AutoDan](https://autodans.github.io/AutoDAN/) `Python`
- [Rival AI](https://github.com/sarthakrastogi/rival) `Python`
- [TextAttack](https://github.com/QData/TextAttack) `Python`

### Reliability Evaluation (of post hoc explanation methods and LLMs evaluations) 

- [BELLS (Benchmark for the Evaluation of LLM Safeguards)](https://github.com/CentreSecuriteIA/BELLS) `Python` `CeSIA - Centre pour la Sécurité de l'IA`
- [BetterBench](https://betterbench.stanford.edu) [Database](https://betterbench.stanford.edu/database.html)
- [openXAI](https://open-xai.github.io) `Python`

### Safety

- [Adversarial Robustness Toolbox (ART)](https://github.com/Trusted-AI/adversarial-robustness-toolbox) `Python`
- [Autoguardrails](https://github.com/SantanderAI/autoguardrails) `Python` `Santander`
- [AIxploit](https://github.com/AINTRUST-AI/aixploit) `Python`
- [BackdoorBench](https://github.com/SCLBD/BackdoorBench) `Python`
- [Bandit](https://github.com/PyCQA/bandit) `Python`
- [Diotra](https://github.com/usnistgov/dioptra) `Python` `NIST`
- [Factool](https://github.com/GAIR-NLP/factool) `Python`
- [Foolbox](https://github.com/bethgelab/foolbox) `Python`
- [Garak](https://github.com/NVIDIA/garak) `Python` `Nvidia`
- [Guardrails](https://github.com/guardrails-ai/guardrails) `Python` [Guardrails Hub](https://hub.guardrailsai.com)
- [Model Inversion Attack ToolBox](https://github.com/ffhibnese/Model-Inversion-Attack-ToolBox) `Python`
- [NeMo Guardrails](https://github.com/NVIDIA/NeMo-Guardrails) `Python` `Amazon`
- [Qwen3Guard](https://github.com/QwenLM/Qwen3Guard) `Python` `Alibaba`
- [RAXE](https://github.com/raxe-ai/raxe-ce) `Python`
- [regf-guard](https://github.com/bradyuan/regf-guard) `Python`
- [Safety CLI](https://github.com/pyupio/safety) `Python`
- [Snyk Agent Scan](https://github.com/snyk/agent-scan) `Python`
- [Vigil](https://github.com/deadbits/vigil-llm)
- [wildguard](https://github.com/allenai/wildguard) `Python` `AllenAI`

### Security

- [Counterfit](https://github.com/Azure/counterfit/) `Python` `Microsoft`
- [detect-secrets](https://github.com/Yelp/detect-secrets) `Python`
- [Modelscan](https://github.com/protectai/modelscan) `Python`
- [NB Defense](https://nbdefense.ai) `Python`
- [PyRIT](https://github.com/Azure/PyRIT) `Python` `Microsoft`
- [Resk-LLM](https://github.com/Resk-Security/Resk-LLM) `Python`
- [Turing Data Safe Haven](https://github.com/alan-turing-institute/data-safe-haven) `Python` `The Alan Turing Institute`

For consumers:

- [Data Breach](https://databreach.com)
- [Have I been pwned?](https://haveibeenpwned.com)
- [Have I Been Trained?](https://haveibeentrained.com)

### Synthetic Data

- [Curator](https://github.com/bespokelabsai/curator)
- [DataSynthesizer: Privacy-Preserving Synthetic Datasets](https://github.com/DataResponsibly/DataSynthesizer) `Python` `Drexel University` `University of Washington`
- [Gretel Synthetics](https://github.com/gretelai/gretel-synthetics) `Python`
- [SmartNoise](https://github.com/opendp/smartnoise-core) `Python` `OpenDP`
- [SDV](https://github.com/sdv-dev/SDV) `Python`
- [Snorkel](https://github.com/snorkel-team/snorkel) `Python`
- [YData Synthetic](https://github.com/ydataai/ydata-synthetic) `Python`

### Sustainability

- [AI Energy Consumption Calculator](https://aienergycalculator.com)
- [AI Energy Score](https://huggingface.co/AIEnergyScore)
- [Azure Sustainability Calculator](https://appsource.microsoft.com/en-us/product/power-bi/coi-sustainability.sustainability_dashboard) `Microsoft`
- [Carbon Tracker](https://github.com/lfwa/carbontracker) [Website](https://carbontracker.info) `Python`
- [CodeCarbon](https://github.com/mlco2/codecarbon) [Website](https://codecarbon.io) `Python`
- [Computer Progress](https://www.computerprogress.com)
- [Eco2AI](https://github.com/sb-ai-lab/Eco2AI) `Python`
- [Green AI Guide procurement criteria builder](https://greenai.guide/tools/ai-procurement/)
- [Green Algorithms](https://www.green-algorithms.org)
- [Impact Framework](https://if.greensoftware.foundation) `API`
- [ML CO2 IMPACT](https://mlco2.github.io/impact/)
- [The ML.ENERGY Data & Toolkit](https://ml.energy/data/) [The ML.ENERGY Leaderboard](https://ml.energy/leaderboard/)

### (RAI) Toolkit

- [Deepchecks](https://github.com/deepchecks/deepchecks) `Python`
- [Dr. Why](https://github.com/ModelOriented/DrWhy) `R` `Warsaw University of Technology`
- [Mercury](https://www.bbvaaifactory.com/mercury/) `Python` `BBVA`
- [Responsible AI Toolbox](https://github.com/microsoft/responsible-ai-toolbox) `Python` `Microsoft`
- [Responsible AI Widgets](https://github.com/microsoft/responsible-ai-widgets) `R` `Microsoft`
- [The Data Cards Playbook](https://pair-code.github.io/datacardsplaybook/) `Python` `Google`
- [Zeno Hub](https://github.com/zeno-ml/zeno-hub) `Python`

### (AI) Watermarking

- [AudioSeal: Proactive Localized Watermarking](https://github.com/facebookresearch/audioseal) `Python` `Facebook`
- [C2PA](https://c2pa.org)
- [declaude](https://declaude.org)
- [MarkLLM: An Open-Source Toolkit for LLM Watermarking](https://github.com/thu-bpm/markllm) `Python`
- [SynthID Text](https://github.com/google-deepmind/synthid-text) `Python` `Google`
- [Watermarks Remover](https://github.com/guillaumemeyer/watermarks-remover)

## Citing this repository

Contributors with over 50 edits can be named coauthors in the citation of visible names. Otherwise, all contributors with fewer than 50 edits are included under "et al."

### Bibtex

```
@misc{arai_repo,
  author={Josep Curto et al.},
  title={Awesome Responsible Artificial Intelligence},
  year={2026},
  note={\url{https://github.com/AthenaCore/AwesomeResponsibleAI}}
}
```

### ACM, APA, Chicago, and MLA

**ACM (Association for Computing Machinery)**

Curto, J., et al. 2026. Awesome Responsible Artificial Intelligence. GitHub. https://github.com/AthenaCore/AwesomeResponsibleAI.

**APA (American Psychological Association) 7th Edition**

Curto, J., et al. (2026). Awesome Responsible Artificial Intelligence. GitHub. https://github.com/AthenaCore/AwesomeResponsibleAI.

**Chicago Manual of Style 17th Edition**

Curto, J., et al. "Awesome Responsible Artificial Intelligence." GitHub. Last modified 2026. https://github.com/AthenaCore/AwesomeResponsibleAI.

**MLA (Modern Language Association) 9th Edition**

Curto, J., et al. "Awesome Responsible Artificial Intelligence". *GitHub*, 2026, https://github.com/AthenaCore/AwesomeResponsibleAI. Accessed 21 Dec 2026.
