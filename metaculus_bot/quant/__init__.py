"""M2 quant module (03b_quant_spec.md): deterministic series forecasts for price/FX/yield, counts and space weather.

``core`` is pure math (no I/O). ``classifier`` maps a question to a series, ``registry`` fetches series
behind an injectable HTTP interface, ``forecaster`` builds a server-legal forecast, ``routing`` decides
override/blend/defer/SHADOW per class (chair decision 6), ``blend`` pools with the LLM ensemble, and
``comment`` renders the quant-only private comment (03c C5).

This package never publishes (03c C4: single-publisher rule); tests grep it for publish calls.
"""
