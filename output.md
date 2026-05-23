myvenv\Scripts\python.exe -m src.run_inference --llm-provider gemini --llm-model models/gemini-2.5-flash --question "What are the main findings of this document?"
C:\Users\utkarsh\OneDrive\Desktop\rag_project\myvenv\Lib\site-packages\llama_index\llms\gemini\base.py:21: FutureWarning: 

All support for the `google.generativeai` package has ended. It will no longer be receiving 
updates or bug fixes. Please switch to the `google.genai` package as soon as possible.
See README for more details:

https://github.com/google-gemini/deprecated-generative-ai-python/blob/main/README.md

  import google.generativeai as genai
[2026-05-23 11:53:22,169] INFO - src.ingestion - Loaded 1 PDF documents from data/raw
[2026-05-23 11:53:22,805] INFO - src.ingestion - Created 78 total nodes and 65 leaf nodes
[2026-05-23 11:53:22,805] INFO - __main__ - Using 65 leaf nodes for retrieval
Loading weights: 100%|██████████████████████████████████████████████████████| 199/199 [00:00<00:00, 4382.90it/s]
Generating embeddings: 100%|████████████████████████████████████████████████████| 65/65 [00:07<00:00,  8.54it/s]
[2026-05-23 11:53:37,902] INFO - src.retrieval - Indexed 65 nodes into Chroma at data/processed/chroma_db/enterprise_rag_docs
[2026-05-23 11:53:37,902] INFO - src.retrieval - Built hybrid retriever with top_k_dense=12 top_k_sparse=12 top_k_fused=16
The Transformer `cache_dir` argument is deprecated. Please pass `cache_dir` via `model_kwargs`, `processor_kwargs`, and/or `config_kwargs` instead.
Loading weights: 100%|██████████████████████████████████████████████████████| 105/105 [00:00<00:00, 2954.86it/s]
[2026-05-23 11:53:45,255] INFO - src.retrieval - Attached reranker model=cross-encoder/ms-marco-MiniLM-L-6-v2 top_n=6
[2026-05-23 11:53:45,723] INFO - src.pipeline_eval - Query engine initialized with provider=gemini model=models/gemini-2.5-flash

=== ANSWER ===
The main findings of this document are:
*   Kelly, Pruitt, and Su (KPS, 2019) provide empirical evidence that anomaly asset characteristics proxy for unobservable and time-varying exposures to risk factors, and that these characteristics predict returns because they help pinpoint compensated aggregate risk exposures.
*   The linearity assumption in the KPS asset pricing model may be violated, and linear approximations to nonlinear models can lead to considerable errors in model predictions.
*   The autoencoder asset pricing model proposed in the document, which is a nonlinear, neural network approach, delivers out-of-sample pricing errors that are far smaller and generally insignificant compared to other leading factor models.
*   This machine learning framework also imposes the economic restriction of no-arbitrage.

=== TOP SOURCES ===

[1] score=-7.5284
Kelly, Pruitt, and Su (KPS, 2019) provide empirical evidence that these
so-called anomaly asset characteristics in fact proxy for unobservable and time-varying exposures to
risk factors, and shows that characteristics contain little (if any) anomalous return predictability once
their explanatory power for factor exposures has been accounted for. In other words, characteristics
appear to predict returns because they help pinpoint compensated aggregate risk exposures.
The asset pricing model proposed by KPS assumes that individual returns ri;tpossess aK-factor
structure:
ri;t=
     (zi;t1)0ft+ui;t: (1)
The factors ftare treated as latent, and the K1 conditional factor exposure 
                                                                            (zi;t1) is a function
of anP1 vector of asset characteristics zi;t1, wherePis potentially high dimensional and strictly
greater than K. KPS make the simplifying assumption that the map from Pcharacteristics to K
bet

[2] score=-7.7405
This deliv-
ers estimates of nonlinear conditional exposures and the associated latent factors. Furthermore,
our machine learning framework imposes the economic restriction of no-arbitrage. Our autoen-
coder asset pricing model delivers out-of-sample pricing errors that are far smaller (and generally
insigni
       cant) compared to other leading factor models.
Key words: Stock returns, conditional asset pricing model, nonlinear factor model, machine
learning, autoencoder, neural networks, big data
ect the views ofviews and opinions expressed are those of the authors and do not necessarily re
AQR Capital Management, its aliates, or its employees; do not constitute an o
                                                                             er, solicitation of an o
                                                                                                     er, or any
advice or recommendation, to purchase any securities or other 
                                                              nancial instruments, and may not be construed as such.
1
Electronic copy available at: https://ssrn.com/abstrac

[3] score=-8.4381
R21 2 3 4 5 6
PCA 3.5 4.7 5.5 6.3 7.1 7.8
IPCA 18.6 32.2 40.7 41.0 41.4 41.7
CA 0 15.6 26.7 33.7 33.5 33.4 33.2
CA 1 17.6 30.3 38.1 37.7 37.3 37.1
CA 2 17.7 29.2 36.8 36.5 36.3 35.9
CA 3 17.6 25.6 30.0 29.5 26.3 23.4
Pred.R2
PCA 0.17 0.10 0.04 0.01 -0.01 -0.03
IPCA 2.20 2.93 3.33 3.32 3.32 3.32
CA 0 2.04 2.84 3.17 3.14 3.12 3.13
CA 1 2.11 2.93 3.27 3.29 3.26 3.26
CA 2 2.10 2.85 3.22 3.22 3.23 3.22
CA 3 2.06 2.57 2.89 2.86 2.58 2.39
Model (b) K
Total.R21 2 3 4 5 6
PCA 3.4 5.1 6.0 6.6 7.3 7.9
IPCA 11.0 11.4 11.9 12.3 12.7 13.1
CA 0 8.5 8.2 7.9 7.6 7.4 7.2
CA 1 15.0 24.6 31.8 32.0 31.9 31.8
CA 2 15.7 23.   



myvenv\Scripts\python.exe -m src.run_eval --gemini-model models/gemini-2.5-flash --force-refresh-dataset
C:\Users\utkarsh\OneDrive\Desktop\rag_project\myvenv\Lib\site-packages\llama_index\llms\gemini\base.py:21: FutureWarning: 

All support for the `google.generativeai` package has ended. It will no longer be receiving 
updates or bug fixes. Please switch to the `google.genai` package as soon as possible.
See README for more details:

https://github.com/google-gemini/deprecated-generative-ai-python/blob/main/README.md

  import google.generativeai as genai
Loading weights: 100%|██████████████████████████████████████████████████████| 199/199 [00:00<00:00, 5513.64it/s]
[2026-05-23 12:05:08,573] INFO - src.ingestion - Loaded 1 PDF documents from data/raw
[2026-05-23 12:05:09,118] INFO - src.ingestion - Created 78 total nodes and 65 leaf nodes
Generating embeddings: 100%|████████████████████████████████████████████████████| 65/65 [00:07<00:00,  8.84it/s]
[2026-05-23 12:05:16,858] INFO - src.retrieval - Indexed 65 nodes into Chroma at data/processed/chroma_db/enterprise_rag_docs
[2026-05-23 12:05:16,859] INFO - src.retrieval - Built hybrid retriever with top_k_dense=8 top_k_sparse=8 top_k_fused=10
The Transformer `cache_dir` argument is deprecated. Please pass `cache_dir` via `model_kwargs`, `processor_kwargs`, and/or `config_kwargs` instead.
Loading weights: 100%|██████████████████████████████████████████████████████| 105/105 [00:00<00:00, 6403.70it/s]
[2026-05-23 12:05:23,955] INFO - src.retrieval - Attached reranker model=cross-encoder/ms-marco-MiniLM-L-6-v2 top_n=4
[2026-05-23 12:05:24,135] INFO - src.pipeline_eval - Query engine initialized with provider=gemini model=models/gemini-2.5-flash
Evaluating:   0%|                                                                        | 0/12 [00:00<?, ?it/s]LLM returned 1 generations instead of requested 3. Proceeding with 1 generations.
Evaluating:   8%|█████▎                                                          | 1/12 [00:04<00:44,  4.07s/it]LLM returned 1 generations instead of requested 3. Proceeding with 1 generations.
LLM returned 1 generations instead of requested 3. Proceeding with 1 generations.
LLM returned 1 generations instead of requested 3. Proceeding with 1 generations.
Evaluating: 100%|███████████████████████████████████████████████████████████████| 12/12 [00:30<00:00,  2.53s/it]
[2026-05-23 12:06:17,555] INFO - src.pipeline_eval - Ragas complete. Faithfulness/AnswerRelevance/ContextPrecision: {'faithfulness': 0.75, 'answer_relevancy': 0.608565359727939, 'context_precision': 0.8749999999375}
RAGAS SUMMARY: {'faithfulness': 0.75, 'answer_relevancy': 0.608565359727939, 'context_precision': 0.8749999999375}