INSERT INTO public.ai_model_pricing
  (provider, model, input_per_million, cached_input_per_million, output_per_million, embedding_per_million, per_image, per_page, per_request, currency, effective_from, notes)
VALUES
  ('deepseek', 'deepseek-chat',      0.28, 0.028, 0.42, NULL, NULL, NULL, NULL, 'USD', '2026-01-01', 'DeepSeek published list price'),
  ('deepseek', 'deepseek-v4-flash',  0.28, 0.028, 0.42, NULL, NULL, NULL, NULL, 'USD', '2026-01-01', 'DeepSeek published list price'),
  ('deepseek', 'deepseek-reasoner',  0.56, 0.056, 1.68, NULL, NULL, NULL, NULL, 'USD', '2026-01-01', 'DeepSeek published list price'),
  ('google',   'google/gemini-embedding-001', NULL, NULL, NULL, 0.15, NULL, NULL, NULL, 'USD', '2026-01-01', 'Gemini embedding list price'),
  ('google',   'google/gemini-3.6-flash', 0.30, NULL, 2.50, NULL, NULL, NULL, NULL, 'USD', '2026-01-01', 'Gemini flash list price, used for image/PDF reading')
ON CONFLICT DO NOTHING;