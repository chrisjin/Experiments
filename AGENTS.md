# ML experiments

- Create a dedicated folder at the repository root when starting each experiment.
- Name the folder using descriptive lowercase keywords separated by underscores, such as `learning_rate_sweep` or `embedding_dimension_ablation`.
- Store the experiment plan, code, configuration, notes, results, and generated artifacts in that experiment's folder. When continuing an existing experiment, use its folder for new work and outputs.
- In the dedicated folder, store any intermediate results / graphs etc. into `reports/preliminary` folder. store in-progress journal results (which will be final when experiments end) into `reports` folder. Store the final summary report and graphs into `reports/final` folder.
- When you implement a new experiment in a new top level folder, please don't import files from another top level folder. If you need to re-use any files, please copy it over to the new folder.
- After you have done code editting, please commit all the changes and all experiment artifacts with a proper message. 
- Run some smoke tests to make sure experiments can run as expected, display the path of in-progress log journals, time estimate to finish before starting the experiments. Run the experiments in background. Don't monitor it.
- When the experiment is done, I will let you know to finalize the report and analysis. After you finish that, please also commit it.

