from experiments.section_6_3.generate_text import run_generate_experiment
from experiments.section_6_3.run_ttp import run_ttp_experiment
def run_section_6_3(title, provider, model_name, limit, offset=0):
    run_generate_experiment(title=title,
                            provider=provider,
                            model_name=model_name,
                            limit=limit,
                            offset=offset)
   
def run_section_6_3_eval(ttp_model, input_filename, output_filename, experiment_dir, limit, offset, provider, generation_model):
    run_ttp_experiment(ttp_model=ttp_model,
                       input_filename=input_filename,
                       output_filename=output_filename,
                       experiment_dir=experiment_dir,
                       limit=limit,
                       offset=offset,
                       provider=provider,
                       generation_model=generation_model)