INSERT INTO public.ai_model_pricing (provider, model, currency, per_image, notes)
SELECT 'bfl', 'flux-2-pro', 'USD', 0.0400000000, 'FLUX.2 Pro list price estimate; update when the account rate is known.'
WHERE NOT EXISTS (
  SELECT 1 FROM public.ai_model_pricing WHERE provider = 'bfl' AND model = 'flux-2-pro'
);

INSERT INTO public.ai_model_pricing (provider, model, currency, per_image, notes)
SELECT 'bfl', 'flux-2-flex', 'USD', 0.0300000000, 'FLUX.2 Flex list price estimate; update when the account rate is known.'
WHERE NOT EXISTS (
  SELECT 1 FROM public.ai_model_pricing WHERE provider = 'bfl' AND model = 'flux-2-flex'
);