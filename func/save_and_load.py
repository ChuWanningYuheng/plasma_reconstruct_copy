import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import matplotlib.cm as cm
import os
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def save_and_plot_projections_plotly(P_obs, n_cameras, img_w, img_h, output_dir='projection_data'):
    """
    Отрисовывает проекции через Plotly с единой цветовой шкалой и сохраняет их.
    Цвета: 0 = черный, макс = белый, промежуточные = красный/желтый (Hot).
    """
    os.makedirs(output_dir, exist_ok=True)

    # Глобальный максимум для фиксации цветовой шкалы на всех графиках
    global_max = P_obs.max()
    if global_max == 0:
        print("Внимание: все проекции нулевые.")
        global_max = 1

    # Создаем сетку сабплотов (1 строка, n колонок)
    fig = make_subplots(
        rows=1, cols=n_cameras, 
        subplot_titles=[f"Camera {i+1}" for i in range(n_cameras)],
        horizontal_spacing=0.05
    )

    print(f"Обработка {n_cameras} проекций. Глобальный максимум (белый): {global_max:.2e}")

    for cam_idx in range(n_cameras):
        # Извлекаем и меняем форму данных
        start_idx = cam_idx * img_w * img_h
        end_idx = (cam_idx + 1) * img_w * img_h
        projection_cam = P_obs[start_idx:end_idx].reshape(img_h, img_w)

        # Создаем Heatmap (в Plotly это аналог imshow для научных данных)
        # zmin/zmax фиксируют шкалу: 0 всегда черный, global_max всегда белый
        heatmap = go.Heatmap(
            z=projection_cam,
            colorscale='Hot',
            zmin=0,
            zmax=global_max,
            showscale=(cam_idx == n_cameras - 1), # Показываем шкалу только у последнего
            colorbar=dict(title="Value", thickness=15) if cam_idx == n_cameras - 1 else None,
            hovertemplate="X: %{x}<br>Y: %{y}<br>Value: %{z:.2e}<extra></extra>"
        )

        fig.add_trace(heatmap, row=1, col=cam_idx + 1)
        
        # Индивидуальное сохранение каждой камеры как PNG
        # Создаем отдельную фигуру для чистого сохранения файла
        single_fig = go.Figure(data=heatmap)
        single_fig.update_layout(
            width=img_w*2, height=img_h*2, 
            margin=dict(l=0, r=0, t=0, b=0),
            xaxis=dict(visible=False), yaxis=dict(visible=False)
        )
        save_path = os.path.join(output_dir, f'camera_{cam_idx+1}_projection.png')
        single_fig.write_image(save_path)

    # Настройка общего вида в Colab
    fig.update_layout(
        height=500, 
        width=400 * n_cameras, 
        title_text="Projections Overview",
        template="plotly_dark" # Темная тема лучше подходит для шкалы Hot
    )
    
    # Инвертируем Y, чтобы origin='lower' как в matplotlib
    fig.update_yaxes(autorange="reversed") 
    
    fig.show()
    print(f"✅ Файлы сохранены в: {os.path.abspath(output_dir)}")

# Пример вызова:
# save_and_plot_projections_plotly(P_obs, n_cameras, img_w, img_h)

def save_and_plot_projections(P_obs, n_cameras, img_w, img_h, output_dir='projection_data'):
    """
    Сохраняет проекции в цветные PNG и выводит их в ряд в Colab.
    Используется единая цветовая шкала: чёрный = 0, белый = максимальное значение по всем проекциям.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Глобальный максимум для единой шкалы
    global_max = P_obs.max()
    if global_max == 0:
        print("Внимание: все проекции нулевые.")
        global_max = 1  # чтобы избежать деления на ноль

    # Рассчитываем размер фигуры (увеличен)
    ratio = img_w / img_h
    fig, axes = plt.subplots(1, n_cameras, figsize=(7 * n_cameras * ratio, 7), squeeze=False)
    axes = axes.flatten()

    print(f"Обработка {n_cameras} проекций, глобальный максимум = {global_max:.3e}")

    for cam_idx in range(n_cameras):
        # Извлекаем данные конкретной камеры
        start_idx = cam_idx * img_w * img_h
        end_idx = (cam_idx + 1) * img_w * img_h
        projection_cam = P_obs[start_idx:end_idx].reshape(img_h, img_w)

        # --- Сохранение цветного PNG с единой нормировкой ---
        norm_data = projection_cam / global_max          # значения в [0,1]
        norm_data = np.clip(norm_data, 0, 1)             # защита от выбросов

        cmap = cm.get_cmap('hot')
        rgb = cmap(norm_data)[:, :, :3]                  # отбрасываем альфа-канал
        rgb_uint8 = (rgb * 255).astype(np.uint8)
        img_color = Image.fromarray(rgb_uint8, 'RGB')
        save_path = os.path.join(output_dir, f'camera_{cam_idx+1}_projection.png')
        img_color.save(save_path)

        # --- Отрисовка в Colab ---
        ax = axes[cam_idx]
        im = ax.imshow(projection_cam, cmap='hot', aspect='equal', origin='lower',
                       vmin=0, vmax=global_max)
        ax.set_title(f"Camera {cam_idx+1}\nMax: {projection_cam.max():.2e}")
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.show()

    print(f"✅ Все файлы сохранены в папку: {os.path.abspath(output_dir)}")