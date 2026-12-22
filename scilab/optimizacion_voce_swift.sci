// ANÁLISIS DE MODELOS CONSTITUTIVOS 

clear; clc;
// =============================================================================
// 1. CONFIGURACIÓN Y CARGA DE DATOS
// =============================================================================
// --- Rutas de Archivos ---
ruta_csv = "../data/datos_sinteticos_ejemplo.csv";
ruta_salida = "../output/resultados_voce_swift.csv";

// --- Parámetros de Simulación y Modelo ---
E = 28633;
max_attempts = 500;

//
alpha_fijo = 0.5;   // Valor de ponderación (ej: 0.5 = 50% Swift, 50% Voce)

// =============================================================================
// 2. Carga y Preparación de Datos
// =============================================================================
try
    datos_experimentales = csvRead(ruta_csv, [], [], "double");
    epsilon_total = datos_experimentales(:, 1);
    sigma_real_total = datos_experimentales(:, 2);
catch
    error("Error: No se pudo cargar el archivo CSV.");
end

// --- Filtrar y ordenar datos ---
mask = ~isnan(epsilon_total) & ~isnan(sigma_real_total) & (epsilon_total >= 0) & (sigma_real_total > 0);
epsilon_total = epsilon_total(mask);
sigma_real_total = sigma_real_total(mask);
if isempty(epsilon_total) then error("No quedan datos válidos."); end
[epsilon_total, idx] = gsort(epsilon_total, 'g', 'i');
sigma_real_total = sigma_real_total(idx);
disp("✅ Datos cargados: " + string(length(epsilon_total)) + " puntos");

// =============================================================================
// 3. PARÁMETROS FIJOS (Reglas del Usuario)
// =============================================================================
sigma_0 = min(sigma_real_total);
epsilon_0 = sigma_0 / E;
sigma_max = max(sigma_real_total);
Q_est = sigma_max - sigma_0;
disp("Parámetros Fijos del Material:");
disp(" Esfuerzo de fluencia (σ₀): " + string(sigma_0));
disp(" Epsilon_0 calculado y fijo: " + string(epsilon_0));
disp(" Alpha fijo para el modelo combinado: " + string(alpha_fijo));

// =============================================================================
// 4. DEFINICIÓN DE MODELOS
// =============================================================================
function sigma = swift_model(epsilon, K, n)
    sigma = K * (max(epsilon + epsilon_0, 1e-9)).^n;
endfunction
function sigma = voce_model(epsilon, b)
    sigma = sigma_0 + Q_est * (1 - exp(-b * epsilon));
endfunction
function sigma = voce_swift_model(epsilon, params, alpha) 
    K = params(1); n = params(2); b = params(3);
    sigma = alpha * swift_model(epsilon, K, n) + (1 - alpha) * voce_model(epsilon, b);
endfunction

// =============================================================================
// 5. FUNCIONES DE OPTIMIZACIÓN Y MÉTRICAS
// =============================================================================
function cost = objective_function_fmin(params, model_func, epsilon, sigma_real)
    try
        if model_func == swift_model then sigma_pred = swift_model(epsilon, params(1), params(2));
        elseif model_func == voce_model then sigma_pred = voce_model(epsilon, params(1));
        end
        if or(isnan(sigma_pred)) | or(isinf(sigma_pred)) then cost = 1e12; return; end
        cost = sum((sigma_real - sigma_pred).^2);
    catch
        cost = 1e12;
    end
endfunction
function err = residual_voce_swift(params, sigma_exp, epsilon, alpha)
    err = sigma_exp - voce_swift_model(epsilon, params, alpha);
endfunction

// --- CORRECCIÓN: La función ahora siempre devuelve 3 valores ---
function [r2, rmse, mae] = calculate_metrics(sigma_real, sigma_pred)
    ss_res = sum((sigma_real - sigma_pred).^2);
    ss_tot = sum((sigma_real - mean(sigma_real)).^2);
    if ss_tot == 0 then r2 = 0; else r2 = 1 - (ss_res / ss_tot); end
    rmse = sqrt(mean((sigma_real - sigma_pred).^2));
    mae = mean(abs(sigma_real - sigma_pred));
endfunction

function [best_params, best_r2] = optimize_robust(model_func, param_ranges, epsilon, sigma_real, model_type)
    best_params = []; best_cost = %inf;
    fmin_opts = optimset("MaxFunEvals", 5000, "MaxIter", 2500);
    disp(sprintf("\nOptimizando %s (%d intentos)...", model_type, max_attempts));
    for attempt = 1:max_attempts
        initial_params = param_ranges(:, 1) + rand(size(param_ranges, 1), 1) .* (param_ranges(:, 2) - param_ranges(:, 1));
        try
            [params, cost] = fminsearch(list(objective_function_fmin, model_func, epsilon, sigma_real), initial_params, fmin_opts);
            if cost < best_cost then best_cost = cost; best_params = params; end
        catch
        end
    end
    if isempty(best_params) then disp("⚠️ La optimización falló."); best_r2 = -1; return; end
    if model_func == swift_model then sigma_pred = swift_model(epsilon, best_params(1), best_params(2));
    elseif model_func == voce_model then sigma_pred = voce_model(epsilon, best_params(1));
    end
    // Se llama a la función corregida pidiendo los 3 resultados
    [best_r2, rmse, mae] = calculate_metrics(sigma_real, sigma_pred);
    disp(sprintf("✅ Optimización completada. Mejor R² = %.8f", best_r2));
endfunction

// =============================================================================
// 6. EJECUCIÓN DE LA OPTIMIZACIÓN
// =============================================================================
// ---  Modelo Swift ---
swift_ranges = [sigma_0, sigma_max * 15; 0.05, 0.9];
[swift_params, r2_swift] = optimize_robust(swift_model, swift_ranges, epsilon_total, sigma_real_total, "Swift");
if ~isempty(swift_params) then K_opt_swift = swift_params(1); n_opt_swift = swift_params(2); else K_opt_swift=0; n_opt_swift=0; r2_swift=0; end

// ---  Modelo Voce ---
voce_ranges = [0.1, 300];
[voce_params, r2_voce] = optimize_robust(voce_model, voce_ranges, epsilon_total, sigma_real_total, "Voce");
if ~isempty(voce_params) then b_opt_voce = voce_params(1); else b_opt_voce=0; r2_voce=0; end

// ---  Modelo Voce-Swift con Warm Start, lsqrsolve y ALPHA FIJO ---
disp(sprintf("\nOptimizando Swift-Voce con alpha fijo = %.2f...", alpha_fijo));

if ~isempty(swift_params) & ~isempty(voce_params)
    
   
    
    
    vs_params0 = zeros(3, 1);
    vs_params0(1:2) = swift_params;   // K, n
    vs_params0(3)   = voce_params;    // b
    
    
    vs_bmin = zeros(3, 1);
    vs_bmin(1) = swift_ranges(1,1); // K_min
    vs_bmin(2) = swift_ranges(2,1); // n_min
    vs_bmin(3) = voce_ranges(1,1);  // b_min
    
    vs_bmax = zeros(3, 1);
    vs_bmax(1) = swift_ranges(1,2); // K_max
    vs_bmax(2) = swift_ranges(2,2); // n_max
    vs_bmax(3) = voce_ranges(1,2);  // b_max

    lsqrsolve_opts = list("ar", 5000, 5000);
    try
        
        [vs_params_opt, res_sv] = lsqrsolve(vs_params0, list(residual_voce_swift, sigma_real_total, epsilon_total, alpha_fijo), vs_bmin, vs_bmax, lsqrsolve_opts);
        K_opt_sv = vs_params_opt(1); n_opt_sv = vs_params_opt(2); b_opt_sv = vs_params_opt(3);
        disp("✅ Optimización Voce-Swift completada.");
    catch
        disp("⚠️ Falló la optimización de Voce-Swift.");
        K_opt_sv = K_opt_swift; n_opt_sv = n_opt_swift; b_opt_sv = b_opt_voce;
    end
    alpha_opt = alpha_fijo; 
else
    disp("⚠️ Se omite la optimización de Voce-Swift.");
    alpha_opt=alpha_fijo; K_opt_sv=K_opt_swift; n_opt_sv=n_opt_swift; b_opt_sv=b_opt_voce;
end

// =============================================================================
// 7. CÁLCULO DE MÉTRICAS Y RESULTADOS FINALES
// =============================================================================
sigma_pred_swift = swift_model(epsilon_total, K_opt_swift, n_opt_swift);
sigma_pred_voce = voce_model(epsilon_total, b_opt_voce);
sigma_pred_sv = voce_swift_model(epsilon_total, [K_opt_sv; n_opt_sv; b_opt_sv], alpha_opt);

[r2_swift, rmse_swift, mae_swift] = calculate_metrics(sigma_real_total, sigma_pred_swift);
[r2_voce, rmse_voce, mae_voce] = calculate_metrics(sigma_real_total, sigma_pred_voce);
[r2_sv, rmse_sv, mae_sv] = calculate_metrics(sigma_real_total, sigma_pred_sv);

disp(sprintf("\n=== RESULTADOS FINALES ==="));
disp(sprintf("Swift:      R² = %.8f | K = %.6f, n = %.6f", r2_swift, K_opt_swift, n_opt_swift));
disp(sprintf("Voce:       R² = %.8f | b = %.6f", r2_voce, b_opt_voce));
disp(sprintf("Voce-Swift: R² = %.8f | α=%.4f (fijo), K=%.6f, n=%.6f, b=%.6f", r2_sv, alpha_opt, K_opt_sv, n_opt_sv, b_opt_sv));
// =============================================================================
// 8. GUARDAR RESULTADOS DETALLADOS EN CSV
// =============================================================================
try
    fd = mopen(ruta_salida, 'w');
    mfprintf(fd, '# RESULTADOS ANÁLISIS MODELOS CONSTITUTIVOS\n');
    mfprintf(fd, '# Archivo de datos: %s\n', ruta_csv);
    mfprintf(fd, '# Fecha: %s\n', string(getdate()));
    mfprintf(fd, '#\n');
    mfprintf(fd, '# PARÁMETROS OPTIMIZADOS:\n');
    mfprintf(fd, '# Swift: K=%.8f, n=%.8f\n', K_opt_swift, n_opt_swift);
    mfprintf(fd, '# Voce: b=%.8f\n', b_opt_voce);
    mfprintf(fd, '# Voce-Swift: alpha=%.8f, K=%.8f, n=%.8f, b=%.8f\n', alpha_opt, K_opt_sv, n_opt_sv, b_opt_sv);
    mfprintf(fd, '#\n');
    mfprintf(fd, '# MÉTRICAS DE AJUSTE:\n');
    mfprintf(fd, '# Swift: R2=%.8f, RMSE=%.4f, MAE=%.4f\n', r2_swift, rmse_swift, mae_swift);
    mfprintf(fd, '# Voce: R2=%.8f, RMSE=%.4f, MAE=%.4f\n', r2_voce, rmse_voce, mae_voce);
    mfprintf(fd, '# Voce-Swift: R2=%.8f, RMSE=%.4f, MAE=%.4f\n', r2_sv, rmse_sv, mae_sv);
    mfprintf(fd, '#\n');
    mfprintf(fd, 'Punto,Deformacion,Sigma_Exp,Sigma_Swift,Sigma_Voce,Sigma_VoceSwift,Res_Swift,Res_Voce,Res_VoceSwift\n');
    
    for i = 1:length(epsilon_total)
        residuo_swift = sigma_real_total(i) - sigma_pred_swift(i);
        residuo_voce = sigma_real_total(i) - sigma_pred_voce(i);
        residuo_sv = sigma_real_total(i) - sigma_pred_sv(i);
        mfprintf(fd, '%d,%.8f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n', ...
                 i, epsilon_total(i), sigma_real_total(i), ...
                 sigma_pred_swift(i), sigma_pred_voce(i), sigma_pred_sv(i), ...
                 residuo_swift, residuo_voce, residuo_sv);
    end
    
    mclose(fd);
    disp('✅ Archivo de resultados guardado en: ' + ruta_salida);
catch
    disp('❌ Error al guardar el archivo. Verifica permisos y ruta.');
    disp('Ruta intentada: ' + ruta_salida);
end

// =============================================================================
// 9. VISUALIZACIÓN
// =============================================================================
figure(1); clf();
plot(epsilon_total, sigma_real_total, 'k.', 'MarkerSize', 6);
plot(epsilon_total, sigma_pred_swift, 'r-', 'LineWidth', 2.5);
plot(epsilon_total, sigma_pred_voce, 'b--', 'LineWidth', 2.5);
plot(epsilon_total, sigma_pred_sv, 'g-.', 'LineWidth', 2.5);
xlabel('Deformación Total, ε_t', 'FontSize', 12);
ylabel('Esfuerzo Verdadero, σ (MPa)', 'FontSize', 12);
title('Ajuste con Alpha Fijo y Optimización de K, n, b', 'FontSize', 14);
legend(['Datos Originales', 'Swift (R²=' + string(r2_swift) + ')', 'Voce (R²=' + string(r2_voce) + ')', 'Voce-Swift (R²=' + string(r2_sv) + ')'], 'in_lower_right');
xgrid();

disp(sprintf("\n=== ANÁLISIS COMPLETADO ==="));
