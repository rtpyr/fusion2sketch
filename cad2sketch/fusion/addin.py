"""Fusion 360 add-in entry point: CAD2Sketch."""

import json
import os
import traceback

import adsk.core
import adsk.fusion

from ..core.engine import project_lines, select_lines, to_palette_payload
from ..core.stylization import load_stroke_bank
from .extract import extract_bodies, timeline_summary

_app = adsk.core.Application.get()
_ui = _app.userInterface
_handlers = []
_palette_id = 'CAD2SketchPreview'
_last_payload = '{}'


def _remember(event, handler):
    event.add(handler)
    _handlers.append(handler)


def _log(message):
    try:
        adsk.core.Application.log('[CAD2Sketch] ' + str(message),
                                  adsk.core.LogLevels.InfoLogLevel,
                                  adsk.core.LogTypes.FileLogType)
    except:
        pass


class _Created(adsk.core.CommandCreatedEventHandler):
    def __init__(self):
        super().__init__()

    def notify(self, args):
        command = args.command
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
        camera_inputs.addFloatSpinnerCommandInput('theta', 'Theta', '', 0, 180, 60, 1)
        camera_inputs.addFloatSpinnerCommandInput('phi', 'Phi', '', 0, 360, 125, 1)
        camera_inputs.addValueInput('radius', 'Distance (bounding-box diagonals)', '',
                                    adsk.core.ValueInput.createByReal(1.4))

        construction = inputs.addGroupCommandInput('constructionGroup', 'Construction Lines')
        construction.isExpanded = True
        construction_input = construction.children.addBoolValueInput(
            'construction', 'Include construction candidates', True, '', True)
        construction_input.tooltipDescription = (
            'Includes the current envelope, sketch scaffold, profile, section, and projection candidates.')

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
        style_inputs.addIntegerSpinnerCommandInput('roughness', 'Stroke roughness (%)', 0, 100, 5, 60)
        resolution = style_inputs.addDropDownCommandInput(
            'resolution', 'Export resolution', adsk.core.DropDownStyles.TextListDropDownStyle)
        for size in (512, 1024, 2048):
            resolution.listItems.add('%d × %d' % (size, size), size == 1024, str(size))
        _remember(command.execute, _Execute())


class _Execute(adsk.core.CommandEventHandler):
    def __init__(self):
        super().__init__()

    def notify(self, args):
        global _last_payload
        try:
            inputs = args.firingEvent.sender.commandInputs
            geometry_inputs = inputs.itemById('geometry').children
            camera_inputs = inputs.itemById('camera').children
            construction_inputs = inputs.itemById('constructionGroup').children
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
            if not visibility_inputs.itemById('visibilityAware').value:
                for line in lines:
                    line['visibility'] = line.pop('render_visibility')
            stroke_bank_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'stroke_bank.json'))
            stroke_bank = load_stroke_bank(stroke_bank_path) if os.path.exists(stroke_bank_path) else None
            resolution_name = style_inputs.itemById('resolution').selectedItem.name
            resolution = int(resolution_name.split(' ')[0])
            payload = to_palette_payload(lines,
                width=resolution, height=resolution,
                roughness=style_inputs.itemById('roughness').value / 100.0,
                stroke_bank=stroke_bank)
            payload['timeline'] = timeline_summary(design) if design else []
            _last_payload = json.dumps(payload)
            palette = _app.userInterface.palettes.itemById(_palette_id)
            if not palette:
                page = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'ui', 'preview.html'))
                palette = _app.userInterface.palettes.add(_palette_id, 'CAD2Sketch Preview',
                    'file:///' + page.replace('\\', '/'), True, True, True, 520, 580)
                _remember(palette.incomingFromHTML, _Incoming())
            palette.sendInfoToHTML('render', _last_payload)
        except:
            _ui.messageBox('CAD2Sketch could not generate the preview:\n' + traceback.format_exc())


class _Incoming(adsk.core.HTMLEventHandler):
    def __init__(self):
        super().__init__()

    def notify(self, args):
        try:
            message = json.loads(args.data)
            if message.get('action') == 'ready':
                args.sender.sendInfoToHTML('render', _last_payload)
        except:
            _ui.messageBox('CAD2Sketch preview palette error:\n' + traceback.format_exc())


def run(context):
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
        _log('run completed; panel=%s control=%s' % (bool(panel), bool(control) if panel else False))
    except:
        error = traceback.format_exc()
        _log('run failed:\n' + error)
        _ui.messageBox('CAD2Sketch failed to start:\n' + error)


def stop(context):
    _log('stop entered')
    try:
        palette = _ui.palettes.itemById(_palette_id)
        if palette:
            palette.deleteMe()
        panel = _ui.allToolbarPanels.itemById('SolidScriptsAddinsPanel')
        control = panel.controls.itemById('CAD2SketchGenerate') if panel else None
        if control:
            control.deleteMe()
        definition = _ui.commandDefinitions.itemById('CAD2SketchGenerate')
        if definition:
            definition.deleteMe()
        _log('stop completed')
    except:
        _log('stop failed:\n' + traceback.format_exc())
    finally:
        _handlers.clear()
