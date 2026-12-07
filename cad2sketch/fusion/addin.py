"""Fusion 360 add-in entry point: CAD2Sketch."""

import json
import os
import tempfile
import time
import traceback
from math import acos, atan2, degrees, sqrt

import adsk.core
import adsk.fusion

from ..core.engine import project_lines, select_lines, to_palette_payload
from ..core.opensketch_export import to_opensketch, write_npr_sketch
from ..core.stylization import load_stroke_bank
from .extract import extract_bodies, timeline_summary

_app = adsk.core.Application.get()
_ui = _app.userInterface
_handlers = []
_palette_id = 'CAD2SketchPreview'
_toolbar_panel_id = 'CAD2SketchToolbarPanel'
_toolbar_panel = None
_last_payload = '{}'


def _remember(event, handler):
    event.add(handler)
    _handlers.append(handler)


def _log(message):
    try:
        with open(os.path.join(tempfile.gettempdir(), 'CAD2Sketch_runtime.log'),
                  'a', encoding='utf-8') as log_file:
            log_file.write('%s %s\n' % (time.strftime('%Y-%m-%d %H:%M:%S'), message))
    except Exception:
        pass
    try:
        adsk.core.Application.log('[CAD2Sketch] ' + str(message),
                                  adsk.core.LogLevels.InfoLogLevel,
                                  adsk.core.LogTypes.FileLogType)
    except:
        pass


def _viewport_camera_angles():
    """Translate Fusion's active camera direction into CAD2Sketch angles."""
    try:
        viewport = _app.activeViewport
        camera = viewport.camera if viewport else None
        if not camera:
            return 60.0, 125.0
        eye, target = camera.eye, camera.target
        delta = (eye.x - target.x, eye.y - target.y, eye.z - target.z)
        distance = sqrt(sum(value * value for value in delta))
        if distance <= 1e-9:
            return 60.0, 125.0
        theta = degrees(acos(max(-1.0, min(1.0, delta[2] / distance))))
        phi = degrees(atan2(delta[1], delta[0])) % 360.0
        return theta, phi
    except Exception:
        return 60.0, 125.0


def _reference_dir():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..',
                                        'local_data', 'reference'))


def _export_root():
    """Root of the per-document export tree (reference: ``data/``)."""
    return os.path.join(os.path.expanduser('~'), 'Documents', 'CAD2Sketch')


def _reference_designers():
    folder = _reference_dir()
    try:
        names = sorted(name[:-len('_bank.json')] for name in os.listdir(folder)
                       if name.endswith('_bank.json'))
    except OSError:
        return []
    return [name for name in names
            if os.path.isfile(os.path.join(folder, 'stylesheets', name + '.json'))]


_reference_cache = {}


def _load_reference_designer(name):
    if name not in _reference_cache:
        from ..core.reference_style import ReferenceBank
        folder = _reference_dir()
        bank_path = os.path.join(folder, name + '_bank.json')
        sheet_path = os.path.join(folder, 'stylesheets', name + '.json')
        if not (os.path.isfile(bank_path) and os.path.isfile(sheet_path)):
            raise FileNotFoundError(
                'CAD2Sketch reference style needs %s and %s' % (bank_path, sheet_path))
        with open(sheet_path, 'r', encoding='utf-8') as stream:
            sheet = json.load(stream)
        _reference_cache[name] = (ReferenceBank.load(bank_path), sheet)
        _log('loaded reference designer %s' % name)
    return _reference_cache[name]


class _Created(adsk.core.CommandCreatedEventHandler):
    def __init__(self):
        super().__init__()

    def notify(self, args):
        try:
            self._build(args)
        except:
            # Fusion silently swallows handler exceptions, which leaves the
            # dialog truncated after the failing input; make it visible.
            _log('command input creation failed:\n' + traceback.format_exc())

    def _build(self, args):
        _log('command created')
        command = args.command
        # Bind execution before building the command UI so an input-creation
        # failure cannot leave the OK button without an execute handler.
        execute_handler = _Execute()
        _remember(command.execute, execute_handler)
        _log('execute handler attached')
        inputs = command.commandInputs
        geometry = inputs.addGroupCommandInput('geometry', 'Geometry')
        geometry.isExpanded = True
        body_input = geometry.children.addSelectionInput(
            'bodies', 'Bodies', 'Select one or more solid or surface bodies')
        body_input.addSelectionFilter('Bodies')
        body_input.setSelectionLimits(1, 0)

        camera = inputs.addGroupCommandInput('camera', 'Camera')
        camera.isExpanded = True
        camera_inputs = camera.children
        theta_default, phi_default = _viewport_camera_angles()
        _log('camera defaults from Fusion viewport: theta=%.2f phi=%.2f' %
             (theta_default, phi_default))
        camera_inputs.addFloatSpinnerCommandInput('theta', 'Theta', '', 0, 180, 1, theta_default)
        camera_inputs.addFloatSpinnerCommandInput('phi', 'Phi', '', 0, 360, 1, phi_default)
        camera_inputs.addValueInput('radius', 'Distance (bounding-box diagonals)', '',
                                    adsk.core.ValueInput.createByReal(1.4))

        construction = inputs.addGroupCommandInput('constructionGroup', 'Construction Lines')
        construction.isExpanded = True
        construction_input = construction.children.addBoolValueInput(
            'construction', 'Include construction candidates', True, '', True)
        construction_input.tooltipDescription = (
            'Includes the current envelope, sketch scaffold, profile, section, and projection candidates.')

        ablations = inputs.addGroupCommandInput('ablations', 'Line ablations')
        ablations.isExpanded = False
        final_only = ablations.children.addBoolValueInput(
            'finalOnly', 'Final-shape feature and silhouette lines only', True, '', True)
        final_only.tooltipDescription = (
            'Hides historical feature edges while keeping the largest sketch frame and final shape. Turn off to show all timeline edges and frames.')
        visible_only = ablations.children.addBoolValueInput(
            'visibleOnly', 'Remove hidden line segments', True, '', False)
        visible_only.tooltipDescription = (
            'Drops sampled line runs classified as hidden by Fusion ray queries.')

        visibility = inputs.addGroupCommandInput('visibilityGroup', 'Visibility')
        visibility.isExpanded = False
        visibility_input = visibility.children.addBoolValueInput(
            'visibilityAware', 'Use visibility when selecting lines', True, '', True)
        visibility_input.tooltipDescription = (
            'When off, visibility does not affect line selection scores. Hidden segments still render lighter.')

        optimization = inputs.addGroupCommandInput('optimization', 'Optimization')
        optimization.isExpanded = True
        optimization_inputs = optimization.children
        all_lines_input = optimization_inputs.addBoolValueInput(
            'allLines', 'Keep all lines', True, '', False)
        all_lines_input.tooltipDescription = 'Keeps every generated candidate and bypasses line selection.'
        construction_weight = optimization_inputs.addFloatSpinnerCommandInput(
            'constructionWeight', 'Construction balance', '', 0, 2, 0.5, 0.05)
        construction_weight.tooltipDescription = (
            'Higher values penalize construction candidates more strongly during line selection.')
        clutter = optimization_inputs.addIntegerSpinnerCommandInput(
            'clutter', 'Clutter reduction (%)', 0, 100, 5, 10)
        clutter.tooltipDescription = 'Higher values penalize crossings and overlapping lines more strongly.'
        solver = optimization_inputs.addDropDownCommandInput('solver', 'Solver',
            adsk.core.DropDownStyles.TextListDropDownStyle)
        solver.listItems.add('auto', True, 'Use Gurobi when importable; missing package falls back, solver errors are shown')
        solver.listItems.add('heuristic', False, 'Use the dependency-free fallback')
        solver.listItems.add('gurobi', False, 'Require Gurobi and a valid license')

        style = inputs.addGroupCommandInput('style', 'Drawing Style')
        style.isExpanded = True
        style_inputs = style.children
        concept_style = style_inputs.addDropDownCommandInput(
            'conceptStyle', 'Concept stroke model', adsk.core.DropDownStyles.TextListDropDownStyle)
        # The CAD2Sketch reference style is the default whenever a designer bank
        # is installed; without one it cannot run, so fall back to Current.
        designers = _reference_designers()
        concept_style.listItems.add('Current', not designers,
                                    'Existing renderer: roughness and optional stroke bank')
        concept_style.listItems.add('OpenSketch procedural', False,
                                    'Rule-based pen passes calibrated on OpenSketch designer strokes')
        concept_style.listItems.add('OpenSketch learned', False,
                                    'Pen passes sampled from a small model fitted on OpenSketch strokes')
        concept_style.listItems.add('CAD2Sketch reference', bool(designers),
                                    'Original CAD2Sketch stroke pipeline: each line is replaced by a '
                                    'real OpenSketch stroke from the chosen designer')
        concept_style.tooltipDescription = (
            'OpenSketch models draw each selected line as one or more light, overlapping, tapered pen '
            'passes with measured overshoot and trajectory variation. Line selection is unchanged.')
        execute_handler.concept_style_input = concept_style
        designer = style_inputs.addDropDownCommandInput(
            'designer', 'Designer (reference)', adsk.core.DropDownStyles.TextListDropDownStyle)
        for name in designers:
            designer.listItems.add(name, name == 'Professional6' or
                                   (name == designers[0] and 'Professional6' not in designers))
        if not designers:
            designer.listItems.add('(no banks in local_data/reference)', True)
        designer.tooltipDescription = (
            'Designer stroke bank and stylesheet used by "CAD2Sketch reference". '
            'Banks are read from local_data/reference/<designer>_bank.json.')
        execute_handler.designer_input = designer
        roughness_input = style_inputs.addIntegerSpinnerCommandInput(
            'roughness', 'Stroke roughness (%)', 0, 100, 5, 60)
        execute_handler.roughness_input = roughness_input
        use_bank = style_inputs.addBoolValueInput(
            'useStrokeBank', 'Match strokes from JSON bank', True, '', True)
        execute_handler.use_stroke_bank_input = use_bank
        use_bank.tooltipDescription = (
            'Uses line-type and shape-aware matching, then applies the bank stroke geometry and style profiles.')
        bank_path = os.path.abspath(os.path.join(
            os.path.dirname(__file__), '..', 'data', 'stroke_bank.json'))
        bank_input = style_inputs.addStringValueInput(
            'strokeBankPath', 'Stroke bank JSON', bank_path)
        execute_handler.stroke_bank_path_input = bank_input
        bank_input.tooltipDescription = (
            'Optional external stroke bank. Entries may include points, stroke_type, line_types, '
            'designer, pressure, opacity_profile, and overshoot.')
        match_top_k_input = style_inputs.addIntegerSpinnerCommandInput(
            'matchTopK', 'Choose among best matches', 1, 50, 1, 10)
        execute_handler.match_top_k_input = match_top_k_input
        style_seed_input = style_inputs.addIntegerSpinnerCommandInput(
            'styleSeed', 'Style variation seed', 0, 1000000, 1, 0)
        execute_handler.style_seed_input = style_seed_input
        resolution = style_inputs.addDropDownCommandInput(
            'resolution', 'Export resolution', adsk.core.DropDownStyles.TextListDropDownStyle)
        execute_handler.resolution_input = resolution
        for size in (512, 1024, 2048):
            resolution.listItems.add('%d × %d' % (size, size), size == 1024, str(size))
        _log('command inputs created')


class _Execute(adsk.core.CommandEventHandler):
    def __init__(self):
        super().__init__()
        self.stroke_bank_path_input = None
        self.resolution_input = None
        self.roughness_input = None
        self.use_stroke_bank_input = None
        self.match_top_k_input = None
        self.style_seed_input = None
        self.concept_style_input = None
        self.designer_input = None

    def notify(self, args):
        global _last_payload
        try:
            _log('execute started')
            inputs = args.firingEvent.sender.commandInputs
            geometry_inputs = inputs.itemById('geometry').children
            camera_inputs = inputs.itemById('camera').children
            construction_inputs = inputs.itemById('constructionGroup').children
            ablation_inputs = inputs.itemById('ablations').children
            visibility_inputs = inputs.itemById('visibilityGroup').children
            optimization_inputs = inputs.itemById('optimization').children
            style_inputs = inputs.itemById('style').children
            body_input = geometry_inputs.itemById('bodies')
            bodies = [body_input.selection(i).entity for i in range(body_input.selectionCount)]
            theta, phi = camera_inputs.itemById('theta').value, camera_inputs.itemById('phi').value
            design = adsk.fusion.Design.cast(_app.activeProduct)
            component = bodies[0].parentComponent if bodies else None
            lines, center = extract_bodies(bodies, theta, phi,
                construction_inputs.itemById('construction').value, component,
                camera_inputs.itemById('radius').value, design)
            _log('geometry extraction completed: %d candidates' % len(lines))
            all_candidates = [dict(line, model_points=list(line.get('points', ()))) for line in lines]
            if ablation_inputs.itemById('finalOnly').value:
                # Ignore sketch frames that reach well outside the part (e.g.
                # sketches with long construction geometry); they otherwise
                # win the "largest frame" pick and dominate the drawing.
                body_points = [point for line in lines
                               if line.get('operation') in ('final-brep', 'final-brep-silhouette')
                               for point in line.get('points', ())]
                if body_points:
                    body_min = [min(point[i] for point in body_points) for i in range(3)]
                    body_max = [max(point[i] for point in body_points) for i in range(3)]
                    slack = 0.25 * sum((body_max[i] - body_min[i]) ** 2 for i in range(3)) ** 0.5
                else:
                    body_min = body_max = None
                oversized_groups = set()
                for line in lines:
                    if line.get('operation') == 'sketch-scaffold' and body_min is not None and any(
                            point[i] < body_min[i] - slack or point[i] > body_max[i] + slack
                            for point in line.get('points', ()) for i in range(3)):
                        oversized_groups.add(line.get('scaffold_group'))
                sketch_frame_lengths = {}
                for line in lines:
                    group = line.get('scaffold_group')
                    points = line.get('points', ())
                    if (line.get('operation') != 'sketch-scaffold' or not group
                            or group in oversized_groups or len(points) < 2):
                        continue
                    length = sum((points[-1][axis] - points[0][axis]) ** 2
                                 for axis in range(3)) ** 0.5
                    sketch_frame_lengths[group] = sketch_frame_lengths.get(group, 0.0) + length
                primary_sketch_frame = max(sketch_frame_lengths, key=sketch_frame_lengths.get) \
                    if sketch_frame_lengths else None
                lines = [line for line in lines
                         if (line.get('operation') in ('final-brep', 'final-brep-silhouette')
                             and line.get('kind') in ('feature', 'silhouette'))
                         or (line.get('kind') == 'scaffold'
                             and (line.get('operation') == 'envelope'
                                  or (line.get('operation') == 'sketch-scaffold'
                                      and line.get('scaffold_group') == primary_sketch_frame)))]
            if ablation_inputs.itemById('visibleOnly').value:
                lines = [line for line in lines if line.get('visibility', 1.0) >= 0.5]
            # Selection intersections, occlusions, and midpoint candidate
            # classification are defined in drawing space, so project before
            # invoking either the Gurobi model or the heuristic.
            lines = project_lines(lines, center, theta, phi, camera_inputs.itemById('radius').value)
            selection_lines = lines
            if not visibility_inputs.itemById('visibilityAware').value:
                selection_lines = [dict(line, render_visibility=line.get('visibility', 1.0),
                                         visibility=1.0) for line in lines]
            lines = select_lines(selection_lines, optimization_inputs.itemById('clutter').value / 100.0,
                                 optimization_inputs.itemById('allLines').value,
                                 construction_weight=optimization_inputs.itemById('constructionWeight').value,
                                 solver=optimization_inputs.itemById('solver').selectedItem.name)
            _log('line selection completed: %d strokes' % len(lines))
            if not visibility_inputs.itemById('visibilityAware').value:
                for line in lines:
                    line['visibility'] = line.pop('render_visibility')
            default_bank_path = os.path.abspath(os.path.join(
                os.path.dirname(__file__), '..', 'data', 'stroke_bank.json'))
            stroke_bank_path = (self.stroke_bank_path_input.value.strip()
                                if self.stroke_bank_path_input is not None else default_bank_path)
            if self.stroke_bank_path_input is None:
                _log('stroke bank path input unavailable; using default path')
            use_stroke_bank = (self.use_stroke_bank_input.value
                               if self.use_stroke_bank_input is not None else False)
            stroke_bank = (load_stroke_bank(stroke_bank_path)
                           if use_stroke_bank and os.path.isfile(stroke_bank_path) else None)
            selected_resolution = (self.resolution_input.selectedItem
                                   if self.resolution_input is not None else None)
            resolution = int(selected_resolution.name.split(' ')[0]) if selected_resolution else 1024
            concept_item = (self.concept_style_input.selectedItem
                            if self.concept_style_input is not None else None)
            if concept_item is None:
                # Mirror the dialog default when the dropdown is unavailable.
                concept_style = 'reference' if _reference_designers() else None
            else:
                concept_style = {'OpenSketch procedural': 'procedural',
                                 'OpenSketch learned': 'learned',
                                 'CAD2Sketch reference': 'reference'}.get(concept_item.name, None)
            reference_bank = reference_stylesheet = None
            if concept_style == 'reference':
                designer_item = (self.designer_input.selectedItem
                                 if self.designer_input is not None else None)
                reference_bank, reference_stylesheet = _load_reference_designer(
                    designer_item.name if designer_item else 'Professional6')
            payload = to_palette_payload(lines,
                width=resolution, height=resolution,
                roughness=(self.roughness_input.value / 100.0
                           if self.roughness_input is not None else 0.6),
                stroke_bank=stroke_bank,
                stroke_seed=(self.style_seed_input.value
                             if self.style_seed_input is not None else 0),
                stroke_top_k=(self.match_top_k_input.value
                              if self.match_top_k_input is not None else 10),
                concept_style=concept_style,
                reference_bank=reference_bank,
                reference_stylesheet=reference_stylesheet)
            model_points = [point for line in all_candidates
                            for point in line.get('model_points', line.get('points', ()))]
            payload['camera'] = {
                'theta': theta, 'phi': phi,
                'radius': camera_inputs.itemById('radius').value,
                'center': list(center),
            }
            payload['model_bounds'] = {
                'min': [min(point[i] for point in model_points) for i in range(3)] if model_points else list(center),
                'max': [max(point[i] for point in model_points) for i in range(3)] if model_points else list(center),
            }
            payload['feature_lines_3d'] = [
                {'points': line.get('model_points', ()), 'kind': line.get('kind', 'feature'),
                 'feature_id': line.get('feature_id', line.get('sequence', index)),
                 'line_type': line.get('kind', 'feature'),
                 'operation': line.get('operation'), 'feature_name': line.get('feature_name', '')}
                for index, line in enumerate(all_candidates)
                if line.get('kind') in ('feature', 'silhouette', 'operation-profile')]
            payload['timeline'] = timeline_summary(design) if design else []
            # As in the released CAD2Sketch, the finished drawing (after line
            # selection and stroke matching) is exported in OpenSketch format.
            payload['npr_sketch'] = to_opensketch(payload)
            try:
                doc = _app.activeDocument
                payload['npr_sketch_path'] = write_npr_sketch(
                    payload, _export_root(), doc.name if doc else 'untitled',
                    theta, phi, camera_inputs.itemById('radius').value)
                _log('exported OpenSketch sketch to %s' % payload['npr_sketch_path'])
            except Exception:
                _log('OpenSketch export failed:\n' + traceback.format_exc())
            _last_payload = json.dumps(payload)
            palette = _app.userInterface.palettes.itemById(_palette_id)
            if not palette:
                page = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'ui', 'preview.html'))
                palette = _app.userInterface.palettes.add(_palette_id, 'CAD2Sketch Preview',
                    'file:///' + page.replace('\\', '/'), True, True, True, 520, 580)
                _remember(palette.incomingFromHTML, _Incoming(palette))
            palette.isVisible = True
            _log('sending preview with %d strokes' % len(payload['lines']))
            palette.sendInfoToHTML('render', _last_payload)
        except:
            error = traceback.format_exc()
            _log('execute failed:\n' + error)
            _ui.messageBox('CAD2Sketch could not generate the preview:\n' + error)


class _Incoming(adsk.core.HTMLEventHandler):
    def __init__(self, palette):
        super().__init__()
        self.palette = palette

    def notify(self, args):
        try:
            message = json.loads(args.data)
            if message.get('action') == 'ready':
                _log('preview page requested render data')
                self.palette.sendInfoToHTML('render', _last_payload)
        except:
            error = traceback.format_exc()
            _log('preview palette callback failed:\n' + error)
            _ui.messageBox('CAD2Sketch preview palette error:\n' + error)


def run(context):
    global _toolbar_panel
    _log('run entered')
    try:
        command_def = _ui.commandDefinitions.itemById('CAD2SketchGenerate')
        if not command_def:
            command_def = _ui.commandDefinitions.addButtonDefinition(
                'CAD2SketchGenerate', 'CAD2Sketch', 'Generate a concept sketch preview from selected bodies.')
        _remember(command_def.commandCreated, _Created())
        panel = _ui.allToolbarPanels.itemById('SolidScriptsAddinsPanel')
        if panel:
            control = panel.controls.itemById('CAD2SketchGenerate')
            if not control:
                control = panel.controls.addCommand(command_def)
            if control:
                control.isPromoted = True

        toolbar_tab = _ui.activeToolbarTab
        if toolbar_tab:
            _toolbar_panel = toolbar_tab.toolbarPanels.itemById(_toolbar_panel_id)
            if not _toolbar_panel:
                _toolbar_panel = toolbar_tab.toolbarPanels.add(
                    _toolbar_panel_id, 'CAD2Sketch')
            if _toolbar_panel:
                toolbar_control = _toolbar_panel.controls.itemById('CAD2SketchGenerate')
                if not toolbar_control:
                    toolbar_control = _toolbar_panel.controls.addCommand(command_def)
                if toolbar_control:
                    toolbar_control.isPromotedByDefault = True
                    toolbar_control.isPromoted = True
        _log('run completed; addinsPanel=%s addinsControl=%s toolbarTab=%s toolbarPanel=%s' %
             (bool(panel), bool(control) if panel else False,
              toolbar_tab.id if toolbar_tab else None, bool(_toolbar_panel)))
    except:
        error = traceback.format_exc()
        _log('run failed:\n' + error)
        _ui.messageBox('CAD2Sketch failed to start:\n' + error)


def stop(context):
    global _toolbar_panel
    _log('stop entered')
    try:
        palette = _ui.palettes.itemById(_palette_id)
        if palette:
            palette.deleteMe()
        panel = _ui.allToolbarPanels.itemById('SolidScriptsAddinsPanel')
        control = panel.controls.itemById('CAD2SketchGenerate') if panel else None
        if control:
            control.deleteMe()
        if _toolbar_panel:
            toolbar_control = _toolbar_panel.controls.itemById('CAD2SketchGenerate')
            if toolbar_control:
                toolbar_control.deleteMe()
            _toolbar_panel.deleteMe()
            _toolbar_panel = None
        definition = _ui.commandDefinitions.itemById('CAD2SketchGenerate')
        if definition:
            definition.deleteMe()
        _log('stop completed')
    except:
        _log('stop failed:\n' + traceback.format_exc())
    finally:
        _handlers.clear()
