from experiments.section_6_3.generate_text import run_generate_experiment
def run_section_6_3(title, provider, model_name, limit, offset=0):
    run_generate_experiment(title=title, provider=provider, model_name=model_name, limit=limit, offset=offset)
   
    