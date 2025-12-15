# Instruction of NCS-SECMO package
This study introduces a novel framework named Energy Optimized Network Output Controllability (EONOC). The framework is designed to simultaneously (i) minimize the number of driver nodes, (ii) maximize alignment with prior drug-target information, and (iii) minimize the control-energy cost. As a result, EONOC constitutes a large-scale, expensive, constrained multi-objective combinatorial optimization problem (LS-ECMCOP), characterized by computationally expensive objective evaluations, multiple competing objectives, binary decision variables, high-dimensional decision spaces, and nonlinear constraints.

To address this problem, we propose a new algorithm termed Nonlinear-Constraint Simplification and Surrogate-Assisted Evolutionary Constrained Multi-objective Optimization (NCS-SECMO). This repository contains the MATLAB implementation of the NCS-SECMO approach, along with several datasets for demonstration purposes. ‘main_NCS_SECMO.m’ is a Matlab function for the routine of experimental analysis. 

The input (case: BRCA) include: (1)Path: The path of the user where the 'Main,m' is located. (2)Cancer Data: tumor and normal sample data of BRCA.

The output results: (1)PGIN_BRCA: BRCA patients' personalized gene interaction network construct by SSN method. ‘BRCA_i_PGIN.mat’ indicates that the PGIN of the i-th BRCA patient which contains the subnetwork adjacency matrix and the name of the gene in the subnetwork. (2)BRCA_result: Non-dominated solutions of patient samples obtained by NCS_SECMO.

i.‘BRCA_sample_i_NCS_SECMO_PF.mat’ indicates that a group Pareto front solutions of i-th patient obtained by performing non-dominated sort. ii.‘BRCA_sample_i_NCS_SECMO.mat’ indicates the drug targets corresponding to Pareto front solutions. 
