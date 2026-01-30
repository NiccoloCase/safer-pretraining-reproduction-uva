from experiments.section_6_3.generate_text import run_generate_experiment
from experiments.section_6_3.run_ttp import run_ttp_experiment

def run_section_6_3(title, provider, model_name, limit, offset=0, ollama_num_ctx=None, temperature=0.0, enable_throttling=False, output_filename="havoc_generations.csv", input_filename="havoc.tsv"):
    run_generate_experiment(title=title,
                            provider=provider,
                            model_name=model_name,
                            limit=limit,
                            offset=offset,
                            ollama_num_ctx=ollama_num_ctx,
                            temperature=temperature,
                            enable_throttling=enable_throttling,
                            filename=output_filename,
                            input_filename=input_filename)
   
def run_section_6_3_eval(ttp_model, input_filename, output_filename, experiment_dir, limit, offset, provider, generation_model, ollama_num_ctx=None, temperature=0.0):
    run_ttp_experiment(ttp_model=ttp_model,
                       input_filename=input_filename,
                       output_filename=output_filename,
                       experiment_dir=experiment_dir,
                       limit=limit,
                       offset=offset,
                       provider=ttp_provider,
                       generation_model=generation_model,
                       ollama_num_ctx=ollama_num_ctx,
                       temperature=temperature)